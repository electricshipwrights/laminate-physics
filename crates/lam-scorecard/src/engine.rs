//! Pure-Rust scorecard engine: `run`, `score`, `render`, `check`, `stale`, `diff`, `list`, `files`, `rescan`, `all`
//! (1-to-1 port of `scripts/scorecard.py`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use lam_vv::e1::validate_e1_block;
use lam_vv::vv_metrics::{check_validation_metric, suite_validation_summary};
use serde_json::{Map, Value, json};

use crate::fmt_py::{fmt_g, fmt_signed_g, round6, to_json_indent1, to_json_py_sorted};
use crate::jval::JVal;
use crate::sha256::Sha256;
use crate::suites::{
    APP_PYRAMIDS, Check, Ctx, EXCLUDED, MEAS_LEVELS, REF_CROSS, REF_EFD,REF_KINDS, ROLE_KINDS,
    RUN_FAILED, SOLVER_ORDER, SPLIT_BLIND, SPLIT_CALIBRATION, SUITES, Suite, VAL_SPLITS, VAL_TIERS,
    VV_CODE, VV_KINDS, VV_SOLUTION, VV_VALIDATION, meas_level_short, role_short, solver_sources,
    solver_title, val_split_short, val_tier_label, val_tier_short, vv_for_ref, vv_label, vv_short,
};

pub const SC_DIR: &str = "validation/results/scorecard";
pub const RUNS_DIR: &str = "validation/results/scorecard/runs";
pub const RAW_DIR: &str = "validation/results/scorecard/raw";
pub const LOGS_DIR: &str = "validation/results/scorecard/logs";
pub const SCORECARD_JSON: &str = "validation/scorecard.json";
pub const SCORECARD_MD: &str = "validation/SCORECARD.md";
pub const SCORECARD_HTML: &str = "docs/scorecard.html";
pub const BASELINES: &str = "validation/baselines.json";
pub const SCHEMA: i64 = 7;
pub const CALIBRATION_MANIFEST: &str = "validation/CALIBRATION_MANIFEST.json";

pub const MAX_STATUS_LINES: usize = 400;
pub const MAX_GAP_ROWS: usize = 60;
pub const MAX_TAIL_LINES: usize = 12;

const VERIF_BUCKETS: &[&str] = &["code_analytic", "code_cross", "solution"];
const PIPELINE_ORDER: &[&str] = &["SA", "LES", "SST", "SST + PLIC"];

/// Runtime configuration holding repo root and active suite/exclusion tables.
pub struct Config {
    pub root: PathBuf,
    pub suites: Vec<Suite>,
    pub excluded: Vec<(String, String)>,
}

impl Config {
    pub fn default_for(root: PathBuf) -> Self {
        Self {
            root,
            suites: SUITES.to_vec(),
            excluded: EXCLUDED
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect(),
        }
    }

    pub fn abs(&self, rel: &str) -> PathBuf {
        self.root.join(rel)
    }

    pub fn load_json(&self, rel: &str) -> Result<Value, String> {
        let p = self.abs(rel);
        let txt = fs::read_to_string(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
        serde_json::from_str(&txt).map_err(|e| format!("parse {}: {e}", p.display()))
    }

    pub fn load_jval(&self, rel: &str) -> Result<JVal, String> {
        let p = self.abs(rel);
        let txt = fs::read_to_string(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
        JVal::parse(&txt).map_err(|e| format!("parse {}: {e}", p.display()))
    }

    pub fn write_text_atomic(&self, rel: &str, text: &str) -> Result<(), String> {
        let dst = self.abs(rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_name = format!(
            ".tmp_{}_{}_{}",
            dst.file_name().and_then(|s| s.to_str()).unwrap_or("out"),
            pid,
            nanos
        );
        let tmp_path = dst.with_file_name(tmp_name);
        let write_res = (|| -> std::io::Result<()> {
            let mut f = fs::File::create(&tmp_path)?;
            f.write_all(text.as_bytes())?;
            f.sync_all()?;
            fs::rename(&tmp_path, &dst)?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("write {}: {e}", dst.display()));
        }
        Ok(())
    }

    pub fn dump_json(&self, rel: &str, val: &Value) -> Result<(), String> {
        let s = to_json_indent1(val)? + "\n";
        self.write_text_atomic(rel, &s)
    }

    pub fn make_ctx(&self) -> Result<Ctx, String> {
        let baselines = self.load_json(BASELINES)?;
        let gates = baselines
            .get("future_phase_gates")
            .cloned()
            .ok_or("missing future_phase_gates in baselines.json")?;
        let targets = baselines
            .get("scorecard_targets")
            .cloned()
            .unwrap_or_else(|| json!({}));
        Ok(Ctx::new(gates, targets, baselines, self.root.clone()))
    }
}

fn git_stdout(root: &Path, args: &[&str]) -> String {
    Command::new("git")
        .args(args)
        .current_dir(root)
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

pub fn has_metal() -> bool {
    cfg!(target_os = "macos")
}

// ---------------------------------------------------------------------------------------------
// Source closure, SHA-256 digests, staleness
// ---------------------------------------------------------------------------------------------

pub fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut h = Sha256::new();
    h.update(&bytes);
    Ok(h.finalize_hex())
}

/// Pure-Rust Python `import` / `from ... import` top-level module scanner (ignoring comments and
/// string literals, including triple-quoted strings) for computing `scripts/<script>` closure.
fn extract_py_imports(src: &str) -> Vec<String> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    // First strip comments and string literals while keeping newlines intact.
    let mut cleaned = String::with_capacity(n);
    let mut i = 0;
    while i < n {
        let b = bytes[i];
        if b == b'#' {
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'\'' || b == b'"' {
            let quote = b;
            let triple = i + 2 < n && bytes[i + 1] == quote && bytes[i + 2] == quote;
            if triple {
                i += 3;
                while i < n {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(n);
                    } else if i + 2 < n
                        && bytes[i] == quote
                        && bytes[i + 1] == quote
                        && bytes[i + 2] == quote
                    {
                        i += 3;
                        break;
                    } else {
                        if bytes[i] == b'\n' {
                            cleaned.push('\n');
                        }
                        i += 1;
                    }
                }
            } else {
                i += 1;
                while i < n {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(n);
                    } else if bytes[i] == quote {
                        i += 1;
                        break;
                    } else if bytes[i] == b'\n' {
                        cleaned.push('\n');
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
            }
            cleaned.push(' ');
            continue;
        }
        // Copy UTF-8 character safely.
        let ch = src[i..].chars().next().unwrap();
        cleaned.push(ch);
        i += ch.len_utf8();
    }

    let mut mods = Vec::new();
    for line in cleaned.lines() {
        for stmt in line.split(';') {
            let s = stmt.trim();
            if let Some(rest) = s.strip_prefix("import").filter(|r| r.starts_with(char::is_whitespace)) {
                for part in rest.split(',') {
                    let tok = part.trim().split_whitespace().next().unwrap_or("");
                    if let Some(top) = tok.split('.').next()
                        && is_py_ident(top)
                    {
                        mods.push(top.to_string());
                    }
                }
            } else if let Some(rest) = s.strip_prefix("from").filter(|r| r.starts_with(char::is_whitespace)) {
                let r = rest.trim_start();
                if r.starts_with('.') {
                    continue; // relative import (level > 0)
                }
                let mod_tok = r.split_whitespace().next().unwrap_or("");
                if let Some(top) = mod_tok.split('.').next()
                    && is_py_ident(top)
                {
                    mods.push(top.to_string());
                }
            }
        }
    }
    mods
}

fn is_py_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

pub fn script_closure(root: &Path, script: Option<&str>) -> Vec<String> {
    let Some(script_name) = script else {
        return Vec::new();
    };
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut todo: Vec<String> = vec![script_name.to_string()];
    while let Some(name) = todo.pop() {
        let rel = format!("scripts/{name}");
        let full = root.join(&rel);
        if seen.contains(&rel) || !full.is_file() {
            continue;
        }
        seen.insert(rel);
        if let Ok(text) = fs::read_to_string(&full) {
            for m in extract_py_imports(&text) {
                todo.push(format!("{m}.py"));
            }
        }
    }
    seen.into_iter().collect()
}

fn rust_solver_dirs(solver: &str) -> &'static [&'static str] {
    match solver {
        "hydro" => &["crates/lam-hydro/src", "crates/lam-opt/src", "crates/lam-artifacts/src"],
        "hullwave" => &["crates/lam-hullwave/src"],
        "hw_ad" => &[
            "crates/lam-hullwave/src",
            "crates/lam-hydro/src",
            "crates/lam-opt/src",
            "crates/lam-sdf/src",
            "crates/lam-artifacts/src",
        ],
        "prop" => &["crates/lam-hullwave/src", "crates/lam-opt/src"],
        "strip" => &["crates/lam-seakeeping/src", "crates/lam-opt/src"],
        "les" => &["crates/lam-cfd/src", "crates/lam-sdf/src", "crates/lam-artifacts/src"],
        "interfoam" => &["crates/lam-cfd/src", "crates/lam-artifacts/src"],
        "seakeeping" => &["crates/lam-seakeeping/src"],
        "geometry" => &[
            "crates/lam-hydro/src",
            "crates/lam-hullwave/src",
            "crates/lam-sdf/src",
            "crates/lam-cad/src",
            "crates/lam-artifacts/src",
        ],
        "multi" => &[
            "crates/lam-artifacts/src",
            "crates/lam-cfd/src",
            "crates/lam-hullwave/src",
            "crates/lam-hydro/src",
            "crates/lam-seakeeping/src",
        ],
        _ => &[],
    }
}

fn rust_validate_extra(rust_suite: &str) -> &'static [&'static str] {
    match rust_suite {
        "m1" => &["crates/lam-validate/src/hydro_m1.rs"],
        "hullwave_cad_seakeeping" => &["crates/lam-validate/src/cad_seakeeping.rs"],
        "sdf_grid" => &["crates/lam-hullwave/src/roll_damping.rs"],
        "solution_verification" => &["crates/lam-vv/src/vv_convergence.rs"],
        "mms_consistency" => &[
            "crates/lam-vv/src/vv_convergence.rs",
            "crates/lam-validate/src/solution_verification.rs",
        ],
        "uq_ensemble" => &[
            "crates/lam-validate/src/vv_uq_ensemble.rs",
            "crates/lam-vv/src/vv_metrics.rs",
            "crates/lam-vv/src/e1.rs",
        ],
        _ => &[],
    }
}

fn walk_files_with_exts(root: &Path, dir: &Path, exts: &[&str], out: &mut BTreeSet<String>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut dirs = Vec::new();
    let mut files = Vec::new();
    for e in entries.flatten() {
        let name = e.file_name();
        let name_str = name.to_string_lossy();
        let path = e.path();
        if path.is_dir() {
            if !name_str.starts_with('.') && !name_str.starts_with('_') {
                dirs.push(path);
            }
        } else if path.is_file() && exts.iter().any(|ext| name_str.ends_with(ext)) {
            files.push(path);
        }
    }
    dirs.sort();
    for f in files {
        if let Ok(rel) = f.strip_prefix(root) {
            out.insert(rel.to_string_lossy().replace('\\', "/"));
        }
    }
    for d in dirs {
        walk_files_with_exts(root, &d, exts, out);
    }
}

pub fn rust_source_files(root: &Path, suite: &Suite) -> Vec<String> {
    let Some(rs) = suite.rust_suite else {
        return Vec::new();
    };
    let mut files = BTreeSet::new();
    let suite_rs = format!("crates/lam-validate/src/{rs}.rs");
    let mut candidates: Vec<&str> = vec![
        "crates/lam-validate/src/lib.rs",
        &suite_rs,
        "crates/lamx/src/main.rs",
    ];
    candidates.extend_from_slice(rust_validate_extra(rs));
    for cand in candidates {
        if root.join(cand).is_file() {
            files.insert(cand.to_string());
        }
    }
    for rel_dir in rust_solver_dirs(suite.solver) {
        let full = root.join(rel_dir);
        if full.is_dir() {
            walk_files_with_exts(root, &full, &[".rs"], &mut files);
        }
    }
    files.into_iter().collect()
}

fn collect_ref_files(root: &Path) -> Vec<String> {
    let mut out = BTreeSet::new();
    let lit_dir = root.join("validation/literature");
    if let Ok(entries) = fs::read_dir(&lit_dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_file()
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.ends_with(".json"))
                && let Ok(rel) = p.strip_prefix(root)
            {
                out.insert(rel.to_string_lossy().replace('\\', "/"));
            }
        }
    }
    if let Ok(entries) = fs::read_dir(root) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir()
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with("lam_"))
                && let Ok(sub) = fs::read_dir(&p)
            {
                for se in sub.flatten() {
                    let sp = se.path();
                    if sp.is_file()
                        && sp
                            .file_name()
                            .and_then(|s| s.to_str())
                            .is_some_and(|n| n.ends_with("_ref.json") || n.ends_with("_exp.json"))
                        && let Ok(rel) = sp.strip_prefix(root)
                    {
                        out.insert(rel.to_string_lossy().replace('\\', "/"));
                    }
                }
            }
        }
    }
    out.into_iter().collect()
}

pub fn source_files(root: &Path, suite: &Suite, runner: &str) -> Vec<String> {
    let mut files = BTreeSet::new();
    for src in suite.sources() {
        let full = root.join(&src);
        if full.is_dir() {
            walk_files_with_exts(root, &full, &[".lam", ".lay"], &mut files);
        } else if full.is_file() {
            files.insert(src);
        }
    }
    let closure = script_closure(root, suite.script);
    for p in &closure {
        files.insert(p.clone());
    }
    let mut text = String::new();
    for p in &closure {
        if let Ok(s) = fs::read_to_string(root.join(p)) {
            text.push_str(&s);
        }
    }
    if runner == "rust" || suite.script.is_none() {
        let rs_files = rust_source_files(root, suite);
        for p in &rs_files {
            files.insert(p.clone());
            if suite.script.is_none()
                && let Ok(s) = fs::read_to_string(root.join(p))
            {
                text.push_str(&s);
            }
        }
    }
    for ref_rel in collect_ref_files(root) {
        let bname = Path::new(&ref_rel)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if text.contains(&format!("\"{bname}\""))
            || text.contains(&format!("'{bname}'"))
            || text.contains(&format!("/{bname}\""))
            || text.contains(&format!("/{bname}'"))
        {
            files.insert(ref_rel);
        }
    }
    files.into_iter().collect()
}

pub fn baseline_sections(cfg: &Config, suite: &Suite) -> Vec<String> {
    let mut text = String::new();
    for p in script_closure(&cfg.root, suite.script) {
        if let Ok(s) = fs::read_to_string(cfg.abs(&p)) {
            text.push_str(&s);
        }
    }
    if suite.script.is_none() {
        for p in rust_source_files(&cfg.root, suite) {
            if let Ok(s) = fs::read_to_string(cfg.abs(&p)) {
                text.push_str(&s);
            }
        }
    }
    let Ok(baselines) = cfg.load_json(BASELINES) else {
        return Vec::new();
    };
    let Some(obj) = baselines.as_object() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (k, v) in obj {
        if v.is_object()
            && k != "scorecard_targets"
            && (text.contains(&format!("\"{k}\"")) || text.contains(&format!("'{k}'")))
        {
            out.push(k.clone());
        }
    }
    out.sort();
    out
}

pub fn sources_digest(cfg: &Config, suite: &Suite, runner: &str) -> Result<String, String> {
    let mut h = Sha256::new();
    for path in source_files(&cfg.root, suite, runner) {
        let d = sha256_file(&cfg.abs(&path))?;
        h.update(format!("{path}\0{d}\n").as_bytes());
    }
    let sections = baseline_sections(cfg, suite);
    if !sections.is_empty() {
        let baselines = cfg.load_json(BASELINES)?;
        for key in sections {
            if let Some(sec) = baselines.get(&key) {
                let s = to_json_py_sorted(sec);
                h.update(format!("{BASELINES}#{key}\0{s}\n").as_bytes());
            }
        }
    }
    Ok(h.finalize_hex()[..20].to_string())
}

pub fn sources_dirty(cfg: &Config, suite: &Suite, runner: &str) -> bool {
    if git_stdout(&cfg.root, &["rev-parse", "--is-inside-work-tree"]) != "true" {
        return false;
    }
    let files = source_files(&cfg.root, suite, runner);
    if !files.is_empty() {
        let mut args = vec!["status", "--porcelain", "--"];
        let refs: Vec<&str> = files.iter().map(|s| s.as_str()).collect();
        args.extend(refs);
        if !git_stdout(&cfg.root, &args).is_empty() {
            return true;
        }
    }
    let sections = baseline_sections(cfg, suite);
    if sections.is_empty() {
        return false;
    }
    let committed_txt = git_stdout(&cfg.root, &["show", &format!("HEAD:{BASELINES}")]);
    let Ok(committed) = serde_json::from_str::<Value>(&committed_txt) else {
        return true;
    };
    let Ok(now) = cfg.load_json(BASELINES) else {
        return true;
    };
    sections
        .iter()
        .any(|k| committed.get(k) != now.get(k))
}

pub fn lamx_stale_sources(root: &Path, lamx_bin: &Path, suite: &Suite) -> Vec<String> {
    let Ok(real) = fs::canonicalize(lamx_bin) else {
        return Vec::new();
    };
    let Ok(bin_mtime) = fs::metadata(&real).and_then(|m| m.modified()) else {
        return Vec::new();
    };
    let mut stale = Vec::new();
    for rel in source_files(root, suite, "rust") {
        if !(rel.ends_with(".lam")
            || rel.ends_with(".lay")
            || rel.ends_with(".rs")
            || rel == "laminate.toml")
        {
            continue;
        }
        if let Ok(mt) = fs::metadata(root.join(&rel)).and_then(|m| m.modified())
            && mt
                .duration_since(bin_mtime)
                .is_ok_and(|d| d > Duration::from_micros(1))
        {
            stale.push(rel);
        }
    }
    stale
}

// ---------------------------------------------------------------------------------------------
// Log scraping, result scrubbing, failure tail
// ---------------------------------------------------------------------------------------------

fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == 0x1b && i + 1 < bytes.len() && bytes[i + 1] == b'[' {
            let mut j = i + 2;
            while j < bytes.len() && (bytes[j].is_ascii_digit() || bytes[j] == b';') {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'm' {
                i = j + 1;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn match_bracket_status(line: &str) -> Option<(&'static str, &str)> {
    let mut search = line;
    while let Some(open) = search.find('[') {
        let after_open = &search[open + 1..];
        if let Some(close) = after_open.find(']') {
            let tag = after_open[..close].trim();
            let matched = match tag {
                "PASS" => Some("pass"),
                "FAIL" => Some("fail"),
                "MET" => Some("met"),
                "MISS" => Some("miss"),
                "GAP" => Some("gap"),
                "SKIP" => Some("skip"),
                _ => None,
            };
            if let Some(st) = matched {
                return Some((st, after_open[close + 1..].trim_start()));
            }
        }
        search = after_open;
    }
    None
}

fn match_word_status(line: &str) -> Option<(&'static str, &str)> {
    let mut s = line.trim_start();
    if let Some(rest) = s.strip_prefix("->").or_else(|| s.strip_prefix(">>")) {
        s = rest.trim_start();
    }
    let (st, rest) = if let Some(r) = s.strip_prefix("PASS") {
        ("pass", r)
    } else if let Some(r) = s.strip_prefix("FAIL") {
        ("fail", r)
    } else {
        return None;
    };
    // Negative lookahead: `(?!\s+\d+\s+SUITE\b)`
    let trimmed_after = rest.trim_start();
    if !rest.is_empty() && rest.starts_with(char::is_whitespace) {
        let mut toks = trimmed_after.split_whitespace();
        if let (Some(t1), Some(t2)) = (toks.next(), toks.next())
            && t1.chars().all(|c| c.is_ascii_digit())
            && (t2 == "SUITE" || t2.starts_with("SUITE:") || t2.strip_prefix("SUITE").is_some_and(|x| !x.starts_with(|c: char| c.is_alphanumeric() || c == '_')))
        {
            return None;
        }
    }
    let rest = rest.strip_prefix(':').unwrap_or(rest);
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let text = rest.trim_start();
    if text.is_empty() {
        return None;
    }
    Some((st, text))
}

fn match_arrow_status(line: &str) -> Option<(&'static str, String)> {
    let s = line.trim_start();
    let rest = s.strip_prefix("->").or_else(|| s.strip_prefix(">>"))?;
    let body = rest.trim_start();
    if body.is_empty() {
        return None;
    }
    let mut best: Option<(usize, &'static str, String)> = None;
    for (kw, st) in [("PASSED", "pass"), ("FAILED", "fail")] {
        let mut offset = 0;
        while let Some(pos) = body[offset..].find(kw) {
            let idx = offset + pos;
            let before = &body[..idx];
            let after = &body[idx + kw.len()..];
            let boundary_after = after
                .chars()
                .next()
                .is_none_or(|c| !(c.is_alphanumeric() || c == '_'));
            if boundary_after
                && !before.is_empty()
                && before.ends_with(char::is_whitespace)
                && !before.trim().is_empty()
            {
                let lhs = before.trim_end();
                if best.as_ref().is_none_or(|(bidx, _, _)| idx < *bidx) {
                    best = Some((idx, st, format!("{lhs} {after}")));
                }
                break;
            }
            offset = idx + kw.len();
        }
    }
    best.map(|(_, st, msg)| (st, msg))
}

pub fn parse_status_lines(log_text: &str) -> Vec<Value> {
    let mut lines = Vec::new();
    for raw in log_text.lines() {
        let line = strip_ansi(raw);
        let parsed = if let Some((st, txt)) = match_bracket_status(&line) {
            Some((st, txt.to_string()))
        } else if let Some((st, txt)) = match_word_status(&line) {
            Some((st, txt.to_string()))
        } else {
            match_arrow_status(&line)
        };
        let Some((status, raw_text)) = parsed else {
            continue;
        };
        let collapsed: String = raw_text.split_whitespace().collect::<Vec<_>>().join(" ");
        let text = collapsed.trim_matches(|c| c == ' ' || c == '!');
        if text.to_uppercase().starts_with("ALL ") {
            continue;
        }
        let trunc: String = text.chars().take(300).collect();
        lines.push(json!({"status": status, "text": trunc}));
        if lines.len() >= MAX_STATUS_LINES {
            break;
        }
    }
    lines
}

fn is_local_path_start(s: &str) -> bool {
    for pfx in ["/var/", "/private/", "/tmp/", "/Users/", "/home/"] {
        if s.starts_with(pfx) {
            return true;
        }
    }
    let b = s.as_bytes();
    b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && b[2] == b'\\'
}

fn contains_local_path(s: &str) -> bool {
    for pfx in ["/var/", "/private/", "/tmp/", "/Users/", "/home/"] {
        if s.contains(pfx) {
            return true;
        }
    }
    let b = s.as_bytes();
    for i in 0..b.len().saturating_sub(2) {
        if b[i].is_ascii_alphabetic() && b[i + 1] == b':' && b[i + 2] == b'\\' {
            return true;
        }
    }
    false
}

pub fn scrub(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, v) in map {
                if k == "stdout" {
                    continue;
                }
                if let Value::String(s) = v
                    && is_local_path_start(s)
                {
                    continue;
                }
                out.insert(k.clone(), scrub(v));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(scrub).collect()),
        other => other.clone(),
    }
}

fn is_noise_line(line: &str) -> bool {
    let t = line.trim_start();
    t.starts_with("lam:")
        || t.starts_with("Compiled runtime")
        || t.starts_with("Runtime Dims")
        || t.starts_with("C99 header")
        || t.starts_with("C99 source")
        || t.starts_with("Metal source")
}

pub fn failure_tail(root: &Path, log_text: &str) -> Vec<String> {
    let repo_prefix = format!("{}/", root.to_string_lossy().trim_end_matches('/'));
    let mut kept = Vec::new();
    for raw in log_text.lines() {
        let line = strip_ansi(raw)
            .trim_end()
            .replace(&repo_prefix, "");
        if line.trim().is_empty() || is_noise_line(&line) || contains_local_path(&line) {
            continue;
        }
        kept.push(line.chars().take(300).collect::<String>());
    }
    if kept.len() > MAX_TAIL_LINES {
        kept.split_off(kept.len() - MAX_TAIL_LINES)
    } else {
        kept
    }
}

// ---------------------------------------------------------------------------------------------
// Execution (`run` / `rescan`)
// ---------------------------------------------------------------------------------------------

fn is_executable_file(p: &Path) -> bool {
    if !p.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(p)
            .map(|m| m.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        true
    }
}

pub fn lam_pin(root: &Path) -> String {
    let Ok(txt) = fs::read_to_string(root.join("laminate.toml")) else {
        return String::new();
    };
    for line in txt.lines() {
        let mut search = line;
        while let Some(idx) = search.find("laminate") {
            let after_lam = &search[idx + "laminate".len()..];
            // Skip workspace/project names such as `laminate-physics`.
            if after_lam.starts_with('-') {
                search = after_lam;
                continue;
            }
            if let Some(at) = after_lam.find('@') {
                let after_at = after_lam[at + 1..].trim_start().trim_start_matches('"');
                let hex: String = after_at
                    .chars()
                    .take_while(|c| c.is_ascii_hexdigit())
                    .collect();
                if hex.len() == 40 {
                    return hex.to_lowercase();
                }
            }
            search = after_lam;
        }
    }
    String::new()
}

pub fn resolve_lamx_bin(root: &Path) -> Option<PathBuf> {
    if let Ok(env_bin) = env::var("LAMX_BIN") {
        let trimmed = env_bin.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if is_executable_file(&p) {
                return Some(p);
            }
        }
    }
    let local = root.join("bazel-bin/crates/lamx/lamx");
    if is_executable_file(&local) {
        return Some(local);
    }
    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            let cand = dir.join("lamx");
            if is_executable_file(&cand) {
                return Some(cand);
            }
        }
    }
    None
}

pub fn resolve_lam_bin(root: &Path) -> (String, bool) {
    let pin = lam_pin(root);
    if let Ok(env_bin) = env::var("LAM_BIN")
        && !env_bin.is_empty()
    {
        let pinned = !pin.is_empty()
            && Path::new(&env_bin)
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.contains(&pin));
        return (env_bin, pinned);
    }
    let bin_cache = env::var("LAM_BAZEL_BIN_CACHE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = env::var("HOME").unwrap_or_default();
            PathBuf::from(home).join(".cache/laminate-physics-bazel/lam-bin")
        });
    if !pin.is_empty()
        && let Ok(entries) = fs::read_dir(&bin_cache)
    {
        let mut matches: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                is_executable_file(p)
                    && p.file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| n.starts_with("lam-") && n.ends_with(&pin))
            })
            .collect();
        matches.sort();
        if let Some(first) = matches.first() {
            return (first.to_string_lossy().to_string(), true);
        }
    }
    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            let cand = dir.join("lam");
            if is_executable_file(&cand) {
                return (cand.to_string_lossy().to_string(), false);
            }
        }
    }
    ("lam".to_string(), false)
}

pub fn cache_dir() -> String {
    if let Ok(v) = env::var("LAMINATE_CACHE_DIR")
        && !v.trim().is_empty()
    {
        return v;
    }
    let home = env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    let base = if cfg!(target_os = "macos") {
        PathBuf::from(home).join("Library/Caches/laminate-physics")
    } else {
        PathBuf::from(home).join(".cache/laminate-physics")
    };
    base.join("scorecard").to_string_lossy().to_string()
}

pub fn host_info() -> Value {
    let os_s = Command::new("uname")
        .arg("-sr")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| env::consts::OS.to_string());
    let machine = env::consts::ARCH.to_string();
    let mut map = Map::new();
    map.insert("os".to_string(), json!(os_s));
    map.insert("machine".to_string(), json!(machine));
    if cfg!(target_os = "macos") {
        if let Ok(o) = Command::new("sysctl").args(["-n", "machdep.cpu.brand_string"]).output() {
            let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
            if !s.is_empty() {
                map.insert("cpu".to_string(), json!(s));
            }
        }
        if let Ok(o) = Command::new("sysctl").args(["-n", "hw.memsize"]).output() {
            let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
            if let Ok(bytes) = s.parse::<u64>() {
                let gb = ((bytes as f64) / ((1u64 << 30) as f64)).round() as u64;
                map.insert("mem_gb".to_string(), json!(gb));
            }
        }
    }
    Value::Object(map)
}

pub fn suite_command(
    suite: &Suite,
    runner: &str,
    lamx_bin: Option<&Path>,
) -> Option<Vec<String>> {
    let use_rust = suite.rust_suite.is_some()
        && (runner == "rust"
            || (runner == "auto" && lamx_bin.is_some())
            || suite.script.is_none());
    if use_rust {
        if !has_metal() && suite.no_metal_args.is_none() {
            return None;
        }
        let bin = lamx_bin?;
        let rs = suite.rust_suite?;
        let mut cmd = vec![
            bin.to_string_lossy().to_string(),
            "validate".to_string(),
            "run".to_string(),
            rs.to_string(),
        ];
        if has_metal()
            && (suite.args.contains(&"--bench-gpu")
                || suite
                    .no_metal_args
                    .is_some_and(|nm| nm != suite.args))
        {
            cmd.push("--bench-gpu".to_string());
        }
        let raw_path = suite.raw_path();
        if !raw_path.is_empty() {
            cmd.push("--json-out".to_string());
            cmd.push(raw_path);
        }
        return Some(cmd);
    }
    let script = suite.script?;
    let args: &[&str] = if has_metal() {
        suite.args
    } else {
        suite.no_metal_args?
    };
    let py = env::var("PYTHON").unwrap_or_else(|_| "python3".to_string());
    let mut cmd = vec![py, format!("scripts/{script}")];
    cmd.extend(args.iter().map(|s| (*s).to_string()));
    if !suite.json_flag.is_empty() {
        cmd.push(suite.json_flag.to_string());
        cmd.push(suite.raw_path());
    }
    Some(cmd)
}

pub fn missing_bricks(root: &Path, suite: &Suite) -> Vec<String> {
    suite
        .bricks
        .iter()
        .filter(|b| !root.join(format!("validation/bricks/{b}.json")).is_file())
        .map(|b| (*b).to_string())
        .collect()
}

fn utc_now_iso() -> String {
    // Civil date conversion (Howard Hinnant's algorithm) — zero external deps.
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let h = rem / 3600;
    let m = (rem % 3600) / 60;
    let s = rem % 60;
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = y + if mo <= 2 { 1 } else { 0 };
    format!("{yr:04}-{mo:02}-{d:02}T{h:02}:{m:02}:{s:02}Z")
}

pub fn parse_utc_iso(s: &str) -> Option<f64> {
    let b = s.as_bytes();
    if b.len() != 20
        || b[4] != b'-'
        || b[7] != b'-'
        || b[10] != b'T'
        || b[13] != b':'
        || b[16] != b':'
        || b[19] != b'Z'
    {
        return None;
    }
    let yr: i64 = s.get(0..4)?.parse().ok()?;
    let mo: u64 = s.get(5..7)?.parse().ok()?;
    let d: u64 = s.get(8..10)?.parse().ok()?;
    let h: i64 = s.get(11..13)?.parse().ok()?;
    let m: i64 = s.get(14..16)?.parse().ok()?;
    let sec: i64 = s.get(17..19)?.parse().ok()?;
    if !(1..=12).contains(&mo)
        || !(1..=31).contains(&d)
        || !(0..=23).contains(&h)
        || !(0..=59).contains(&m)
        || !(0..=60).contains(&sec)
    {
        return None;
    }
    let y = yr - if mo <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let mp = if mo > 2 { mo - 3 } else { mo + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + (doe as i64) - 719468;
    Some((days * 86400 + h * 3600 + m * 60 + sec) as f64)
}

pub fn run_suite(
    cfg: &Config,
    suite: &Suite,
    lam_bin: &str,
    pinned: bool,
    host: &Value,
    runner: &str,
    lamx_bin: Option<&Path>,
) -> Result<Value, String> {
    let mut effective_runner = runner;
    if suite.rust_suite.is_some()
        && let Some(bin) = lamx_bin
        && (matches!(runner, "rust" | "auto") || suite.script.is_none())
    {
        let stale = lamx_stale_sources(&cfg.root, bin, suite);
        if !stale.is_empty() {
            let shown = if stale.len() > 3 {
                format!("{} (+{} more)", stale[..3].join(", "), stale.len() - 3)
            } else {
                stale.join(", ")
            };
            if runner == "rust" || suite.script.is_none() {
                return Err(format!(
                    "lamx binary `{}` is older than modified source(s) for `{}`: {shown}. Rebuild with `bazel build --compilation_mode=opt //crates/lamx:lamx` before running.",
                    bin.display(),
                    suite.id
                ));
            }
            eprintln!(
                "      note: lamx binary is older than {shown}; falling back to Python for {} (rebuild `//crates/lamx:lamx` to use Rust)",
                suite.id
            );
            effective_runner = "python";
        }
    }

    let cmd = suite_command(suite, effective_runner, lamx_bin);
    let used_rust = cmd
        .as_ref()
        .zip(lamx_bin)
        .is_some_and(|(c, b)| c.first().is_some_and(|a0| a0 == &b.to_string_lossy()));
    let source_runner = if used_rust { "rust" } else { "python" };
    let mut meta = Map::new();
    meta.insert("suite".to_string(), json!(suite.id));
    meta.insert("started_utc".to_string(), json!(utc_now_iso()));
    meta.insert("git_sha".to_string(), json!(git_stdout(&cfg.root, &["rev-parse", "HEAD"])));
    meta.insert("sources_dirty".to_string(), json!(sources_dirty(cfg, suite, source_runner)));
    meta.insert("sources_digest".to_string(), json!(sources_digest(cfg, suite, source_runner)?));
    meta.insert("lam_pin".to_string(), json!(lam_pin(&cfg.root)));
    meta.insert("lam_bin_pinned".to_string(), json!(if used_rust { false } else { pinned }));
    meta.insert("host".to_string(), host.clone());
    if used_rust {
        meta.insert("runner".to_string(), json!("rust"));
    }

    let Some(cmd) = cmd else {
        let reason = if (runner == "rust" || suite.script.is_none()) && suite.rust_suite.is_some() {
            "missing lamx binary (build //crates/lamx:lamx or set LAMX_BIN)"
        } else {
            "needs Apple Metal"
        };
        meta.insert("status".to_string(), json!("skipped"));
        meta.insert("skip_reason".to_string(), json!(reason));
        return Ok(Value::Object(meta));
    };

    let lacking = missing_bricks(&cfg.root, suite);
    if !lacking.is_empty() {
        meta.insert("status".to_string(), json!("skipped"));
        meta.insert(
            "skip_reason".to_string(),
            json!(format!(
                "missing baked bricks: {} (see validation/bricks/README.md)",
                lacking.join(", ")
            )),
        );
        return Ok(Value::Object(meta));
    }

    let cmd_prefix = if used_rust { "lamx" } else { "python3" };
    let mut cmd_display = vec![cmd_prefix.to_string()];
    cmd_display.extend_from_slice(&cmd[1..]);
    meta.insert("command".to_string(), json!(cmd_display.join(" ")));

    fs::create_dir_all(cfg.abs(LOGS_DIR)).map_err(|e| e.to_string())?;
    fs::create_dir_all(cfg.abs(RAW_DIR)).map_err(|e| e.to_string())?;
    let raw_path = suite.raw_path();
    if !suite.json_flag.is_empty() && cfg.abs(&raw_path).exists() {
        let _ = fs::remove_file(cfg.abs(&raw_path));
    }
    let wall_start = SystemTime::now();
    let log_path = cfg.abs(&format!("{LOGS_DIR}/{}.log", suite.id));
    let log_file = fs::File::create(&log_path).map_err(|e| e.to_string())?;
    let log_err = log_file.try_clone().map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let mut child = Command::new(&cmd[0])
        .args(&cmd[1..])
        .current_dir(&cfg.root)
        .env("LAM_BIN", lam_bin)
        .env("PYTHONUNBUFFERED", "1")
        .env("LAMINATE_CACHE_DIR", cache_dir())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_err))
        .spawn()
        .map_err(|e| format!("spawn {}: {e}", cmd[0]))?;

    let timeout = Duration::from_secs(suite.timeout_s);
    let (rc, status): (Option<i32>, &'static str) = loop {
        if let Some(st) = child.try_wait().map_err(|e| e.to_string())? {
            let code = st.code().unwrap_or(-1);
            break (Some(code), if code == 0 { "ok" } else { "failed" });
        }
        if t0.elapsed() >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            break (None, "timeout");
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let wall_s = (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0;
    meta.insert("wall_s".to_string(), json!(wall_s));
    meta.insert("exit_code".to_string(), match rc { Some(c) => json!(c), None => Value::Null });
    meta.insert("status".to_string(), json!(status));

    let log_bytes = fs::read(&log_path).unwrap_or_default();
    let text = String::from_utf8_lossy(&log_bytes).into_owned();
    meta.insert("status_lines".to_string(), json!(parse_status_lines(&text)));

    if !suite.json_flag.is_empty() && cfg.abs(&raw_path).is_file() {
        match cfg.load_json(&raw_path) {
            Ok(v) => {
                cfg.dump_json(&raw_path, &scrub(&v))?;
            }
            Err(e) => {
                meta.insert("raw_error".to_string(), json!(format!("result file is not valid JSON: {e}")));
            }
        }
    }
    if !raw_path.is_empty() && cfg.abs(&raw_path).is_file() {
        let mtime = fs::metadata(cfg.abs(&raw_path))
            .and_then(|m| m.modified())
            .ok();
        let older = mtime.is_some_and(|mt| {
            wall_start
                .checked_sub(Duration::from_secs(2))
                .is_some_and(|cutoff| mt < cutoff)
        });
        if older {
            meta.insert("result_unwritten".to_string(), json!(true));
        } else {
            meta.insert("result_sha256".to_string(), json!(sha256_file(&cfg.abs(&raw_path))?));
        }
    }
    if status != "ok" {
        meta.insert("log_tail".to_string(), json!(failure_tail(&cfg.root, &text)));
    }
    Ok(Value::Object(meta))
}

// ---------------------------------------------------------------------------------------------
// Scoring & Summary
// ---------------------------------------------------------------------------------------------

fn result_problem(cfg: &Config, suite: &Suite, meta: &Value) -> String {
    let raw_path = suite.raw_path();
    let status = meta.get("status").and_then(|v| v.as_str()).unwrap_or("");
    if raw_path.is_empty() || !matches!(status, "ok" | "failed") {
        return String::new();
    }
    let unwritten = meta
        .get("result_unwritten")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if unwritten || !cfg.abs(&raw_path).is_file() {
        return if status == "ok" {
            format!("the run did not write {raw_path}")
        } else {
            String::new()
        };
    }
    if let Some(expected_sha) = meta.get("result_sha256").and_then(|v| v.as_str())
        && !expected_sha.is_empty()
        && let Ok(actual) = sha256_file(&cfg.abs(&raw_path))
        && actual != expected_sha
    {
        return format!(
            "{raw_path} has changed since this suite was recorded; re-run it with `bazel run //crates/lam-scorecard:scorecard -- run --only {}`",
            suite.id
        );
    }
    String::new()
}

pub fn score_suite(cfg: &Config, suite: &Suite, ctx: &Ctx) -> Value {
    score_suite_with_custom(cfg, suite, ctx, None)
}

pub fn score_suite_with_custom(
    cfg: &Config,
    suite: &Suite,
    ctx: &Ctx,
    custom_extract: Option<&dyn Fn(&JVal, &Ctx) -> Result<Vec<Check>, String>>,
) -> Value {
    let mut entry = Map::new();
    entry.insert("id".to_string(), json!(suite.id));
    entry.insert("title".to_string(), json!(suite.title));
    entry.insert("solver".to_string(), json!(suite.solver));
    entry.insert("vv".to_string(), json!(suite.vv));
    entry.insert("script".to_string(), json!(suite.runner_label()));
    if !suite.val_tier.is_empty() {
        entry.insert("val_tier".to_string(), json!(suite.val_tier));
    }
    if !suite.val_split.is_empty() {
        entry.insert("val_split".to_string(), json!(suite.val_split));
    }
    if !suite.measurement_level.is_empty() {
        entry.insert("measurement_level".to_string(), json!(suite.measurement_level));
    }
    if !suite.applications.is_empty() {
        entry.insert("applications".to_string(), json!(suite.applications));
    }

    let run_path = format!("{RUNS_DIR}/{}.json", suite.id);
    if !cfg.abs(&run_path).is_file() {
        entry.insert("run".to_string(), json!({"status": "not_run"}));
        entry.insert("status_lines".to_string(), json!({}));
        entry.insert("checks".to_string(), json!([]));
        return Value::Object(entry);
    }
    let meta = match cfg.load_json(&run_path) {
        Ok(m) => m,
        Err(e) => {
            entry.insert("run".to_string(), json!({"status": "not_run"}));
            entry.insert("status_lines".to_string(), json!({}));
            entry.insert("checks".to_string(), json!([]));
            entry.insert("extract_error".to_string(), json!(e));
            return Value::Object(entry);
        }
    };

    let mut run = Map::new();
    for k in [
        "status",
        "started_utc",
        "git_sha",
        "sources_dirty",
        "sources_digest",
        "lam_pin",
        "lam_bin_pinned",
        "wall_s",
        "exit_code",
        "command",
        "skip_reason",
    ] {
        if let Some(v) = meta.get(k) {
            run.insert(k.to_string(), v.clone());
        }
    }
    if let Some(cpu) = meta
        .get("host")
        .and_then(|h| h.get("cpu"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        run.insert("host".to_string(), json!(cpu));
    }
    let run_status = run
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let mut pass_n = 0usize;
    let mut fail_n = 0usize;
    let mut failing = Vec::new();
    if let Some(lines) = meta.get("status_lines").and_then(|v| v.as_array()) {
        for ln in lines {
            let st = ln
                .get("status")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_uppercase();
            if matches!(st.as_str(), "PASS" | "MET") {
                pass_n += 1;
            } else if matches!(st.as_str(), "FAIL" | "MISS" | "GAP") {
                fail_n += 1;
                if let Some(t) = ln.get("text").and_then(|v| v.as_str()) {
                    failing.push(json!(t));
                }
            }
        }
    }
    entry.insert("run".to_string(), Value::Object(run));
    entry.insert(
        "status_lines".to_string(),
        json!({"pass": pass_n, "fail": fail_n, "failing": failing}),
    );
    if run_status != "ok"
        && let Some(tail) = meta.get("log_tail").filter(|v| v.as_array().is_some_and(|a| !a.is_empty()))
    {
        entry.insert("log_tail".to_string(), tail.clone());
    }

    let mut checks: Vec<Check> = Vec::new();
    let problem = result_problem(cfg, suite, &meta);
    let unwritten = meta
        .get("result_unwritten")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let raw_path = suite.raw_path();
    let has_extractor = custom_extract.is_some() || suite.extract.is_some();

    if !problem.is_empty() {
        entry.insert("extract_error".to_string(), json!(problem));
    } else if has_extractor
        && matches!(run_status.as_str(), "ok" | "failed")
        && !unwritten
        && !raw_path.is_empty()
        && cfg.abs(&raw_path).is_file()
    {
        match cfg.load_jval(&raw_path) {
            Ok(raw) => {
                let res = if let Some(f) = custom_extract {
                    f(&raw, ctx)
                } else {
                    suite.extract.unwrap().run(&raw, ctx)
                };
                match res {
                    Ok(cs) => checks = cs,
                    Err(e) => {
                        entry.insert("extract_error".to_string(), json!(e));
                    }
                }
            }
            Err(e) => {
                entry.insert("extract_error".to_string(), json!(e));
            }
        }
    }

    // Validate extracted checks
    let mut id_counts: HashMap<&str, usize> = HashMap::new();
    for c in &checks {
        *id_counts.entry(c.id.as_str()).or_insert(0) += 1;
    }
    let mut dupes: Vec<&str> = id_counts
        .into_iter()
        .filter(|&(_, n)| n > 1)
        .map(|(id, _)| id)
        .collect();
    dupes.sort();

    let mut bad_vv = BTreeSet::new();
    let mut bad_tier = BTreeSet::new();
    let mut missing_tier = BTreeSet::new();
    let mut stray_tier = BTreeSet::new();
    let mut bad_split = BTreeSet::new();
    let mut missing_split = BTreeSet::new();
    let mut stray_split = BTreeSet::new();
    let mut bad_meas = BTreeSet::new();
    let mut missing_meas = BTreeSet::new();
    let mut stray_meas = BTreeSet::new();

    for c in &checks {
        let vv = c.vv_category();
        if !VV_KINDS.contains(&vv) {
            bad_vv.insert(vv);
        }
        if !c.val_tier.is_empty() && !VAL_TIERS.contains(&c.val_tier) {
            bad_tier.insert(c.val_tier);
        }
        if vv == VV_VALIDATION && c.val_tier.is_empty() && suite.val_tier.is_empty() {
            missing_tier.insert(c.id.as_str());
        }
        if vv != VV_VALIDATION && !c.val_tier.is_empty() {
            stray_tier.insert(c.id.as_str());
        }
        if !c.val_split.is_empty() && !VAL_SPLITS.contains(&c.val_split) {
            bad_split.insert(c.val_split);
        }
        if vv == VV_VALIDATION && c.val_split.is_empty() && suite.val_split.is_empty() {
            missing_split.insert(c.id.as_str());
        }
        if vv != VV_VALIDATION && !c.val_split.is_empty() {
            stray_split.insert(c.id.as_str());
        }
        if !c.measurement_level.is_empty() && !MEAS_LEVELS.contains(&c.measurement_level) {
            bad_meas.insert(c.measurement_level);
        }
        if vv == VV_VALIDATION && c.measurement_level.is_empty() && suite.measurement_level.is_empty() {
            missing_meas.insert(c.id.as_str());
        }
        if vv != VV_VALIDATION && !c.measurement_level.is_empty() {
            stray_meas.insert(c.id.as_str());
        }
    }

    let mut errors = Vec::new();
    if !dupes.is_empty() {
        errors.push(format!("duplicate check ids: {}", dupes.iter().take(5).copied().collect::<Vec<_>>().join(", ")));
    }
    if !bad_vv.is_empty() {
        errors.push(format!("unknown vv category: {}", bad_vv.into_iter().collect::<Vec<_>>().join(", ")));
    }
    if !bad_tier.is_empty() {
        errors.push(format!("unknown val_tier: {}", bad_tier.into_iter().collect::<Vec<_>>().join(", ")));
    }
    if !missing_tier.is_empty() {
        errors.push(format!("missing val_tier on empirical validation checks: {}", missing_tier.into_iter().take(5).collect::<Vec<_>>().join(", ")));
    }
    if !stray_tier.is_empty() {
        errors.push(format!("val_tier set on non-empirical checks: {}", stray_tier.into_iter().take(5).collect::<Vec<_>>().join(", ")));
    }
    if !bad_split.is_empty() {
        errors.push(format!("unknown val_split: {}", bad_split.into_iter().collect::<Vec<_>>().join(", ")));
    }
    if !missing_split.is_empty() {
        errors.push(format!("missing val_split on empirical validation checks: {}", missing_split.into_iter().take(5).collect::<Vec<_>>().join(", ")));
    }
    if !stray_split.is_empty() {
        errors.push(format!("val_split set on non-empirical checks: {}", stray_split.into_iter().take(5).collect::<Vec<_>>().join(", ")));
    }
    if !bad_meas.is_empty() {
        errors.push(format!("unknown measurement_level: {}", bad_meas.into_iter().collect::<Vec<_>>().join(", ")));
    }
    if !missing_meas.is_empty() {
        errors.push(format!("missing measurement_level on empirical validation checks: {}", missing_meas.into_iter().take(5).collect::<Vec<_>>().join(", ")));
    }
    if !stray_meas.is_empty() {
        errors.push(format!("measurement_level set on non-empirical checks: {}", stray_meas.into_iter().take(5).collect::<Vec<_>>().join(", ")));
    }
    if !errors.is_empty() {
        let joined = errors.join("; ");
        let msg = match entry.get("extract_error").and_then(|v| v.as_str()) {
            Some(prev) => format!("{prev}; {joined}"),
            None => joined,
        };
        entry.insert("extract_error".to_string(), json!(msg));
    }

    let mut serialized: Vec<Value> = Vec::with_capacity(checks.len());
    for c in &checks {
        let mut d = c.to_json();
        if let Some(obj) = d.as_object_mut() {
            let is_val = obj.get("vv").and_then(|v| v.as_str()) == Some(VV_VALIDATION);
            if is_val {
                if !obj.contains_key("val_tier") && !suite.val_tier.is_empty() {
                    obj.insert("val_tier".to_string(), json!(suite.val_tier));
                }
                if !obj.contains_key("val_split") && !suite.val_split.is_empty() {
                    obj.insert("val_split".to_string(), json!(suite.val_split));
                }
                if !obj.contains_key("measurement_level") && !suite.measurement_level.is_empty() {
                    obj.insert("measurement_level".to_string(), json!(suite.measurement_level));
                }
            }
        }
        if let Some(vm) = check_validation_metric(&d)
            && let Some(obj) = d.as_object_mut()
        {
            obj.insert("v_metric".to_string(), json!(round6(vm)));
        }
        serialized.push(d);
    }

    let vm_sum = suite_validation_summary(&serialized);
    entry.insert("checks".to_string(), Value::Array(serialized));
    if vm_sum.get("n_v").and_then(|v| v.as_u64()).unwrap_or(0) > 0 {
        entry.insert("validation_metrics".to_string(), vm_sum);
    }
    Value::Object(entry)
}

fn check_vv<'a>(c: &'a Value) -> &'a str {
    if let Some(v) = c.get("vv").and_then(|s| s.as_str()).filter(|s| !s.is_empty()) {
        return v;
    }
    vv_for_ref(c.get("ref").and_then(|s| s.as_str()).unwrap_or(REF_EFD))
}

fn verif_bucket(c: &Value) -> Option<&'static str> {
    let vv = check_vv(c);
    if vv == VV_SOLUTION {
        return Some("solution");
    }
    if vv == VV_CODE {
        return Some(if c.get("ref").and_then(|s| s.as_str()) == Some(REF_CROSS) {
            "code_cross"
        } else {
            "code_analytic"
        });
    }
    None
}

#[derive(Default, Clone, Copy)]
struct Tally {
    met: u64,
    total: u64,
}

impl Tally {
    fn to_json(self) -> Value {
        json!({"met": self.met, "total": self.total})
    }
}

fn v_agg(vals: &[f64]) -> Value {
    if vals.is_empty() {
        json!({"mean": Value::Null, "n": 0})
    } else {
        let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
        json!({"mean": round6(mean), "n": vals.len()})
    }
}

pub fn summarize(suites: &[Value]) -> Value {
    let mut by_solver: BTreeMap<String, BTreeMap<String, Tally>> = BTreeMap::new();
    let mut vv_by_solver: BTreeMap<String, BTreeMap<String, Tally>> = BTreeMap::new();
    let mut verif_by_solver: BTreeMap<String, BTreeMap<String, Tally>> = BTreeMap::new();
    let mut val_by_solver: BTreeMap<String, Tally> = BTreeMap::new();
    let mut val_by_tier: BTreeMap<&str, Tally> = VAL_TIERS.iter().map(|&t| (t, Tally::default())).collect();
    let mut val_by_split: BTreeMap<&str, Tally> = VAL_SPLITS.iter().map(|&s| (s, Tally::default())).collect();
    let mut val_by_solver_split: BTreeMap<String, BTreeMap<String, Tally>> = BTreeMap::new();
    let mut val_by_meas: BTreeMap<&str, Tally> = MEAS_LEVELS.iter().map(|&m| (m, Tally::default())).collect();
    let mut val_by_solver_meas: BTreeMap<String, BTreeMap<String, Tally>> = BTreeMap::new();
    let mut val_v_all: Vec<f64> = Vec::new();
    let mut val_v_by_split: BTreeMap<&str, Vec<f64>> = VAL_SPLITS.iter().map(|&s| (s, Vec::new())).collect();
    let mut val_v_by_solver: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut val_v_by_solver_split: BTreeMap<String, BTreeMap<String, Vec<f64>>> = BTreeMap::new();

    for s in suites {
        let s_solver = s.get("solver").and_then(|v| v.as_str()).unwrap_or("");
        let s_tier = s.get("val_tier").and_then(|v| v.as_str()).unwrap_or("");
        let s_split = s.get("val_split").and_then(|v| v.as_str()).unwrap_or("");
        let s_meas = s.get("measurement_level").and_then(|v| v.as_str()).unwrap_or("");
        let Some(checks) = s.get("checks").and_then(|v| v.as_array()) else {
            continue;
        };
        for c in checks {
            let solver = c.get("solver").and_then(|v| v.as_str()).unwrap_or(s_solver);
            let vv = check_vv(c);
            if vv == VV_VALIDATION {
                let vm = c
                    .get("v_metric")
                    .and_then(|v| v.as_f64())
                    .or_else(|| check_validation_metric(c));
                if let Some(v) = vm
                    && v.is_finite()
                {
                    val_v_all.push(v);
                    val_v_by_solver.entry(solver.to_string()).or_default().push(v);
                    let split_v = c
                        .get("val_split")
                        .and_then(|x| x.as_str())
                        .filter(|x| !x.is_empty())
                        .unwrap_or(s_split);
                    if let Some(vec) = val_v_by_split.get_mut(split_v) {
                        vec.push(v);
                        val_v_by_solver_split
                            .entry(solver.to_string())
                            .or_default()
                            .entry(split_v.to_string())
                            .or_default()
                            .push(v);
                    }
                }
            }
            let status = c.get("status").and_then(|v| v.as_str()).unwrap_or("");
            if status == "info" {
                continue;
            }
            let met = u64::from(status == "met");
            let ref_k = c.get("ref").and_then(|v| v.as_str()).unwrap_or(REF_EFD);
            let cell = by_solver
                .entry(solver.to_string())
                .or_default()
                .entry(ref_k.to_string())
                .or_default();
            cell.total += 1;
            cell.met += met;

            if !VV_KINDS.contains(&vv) {
                continue;
            }
            let vcell = vv_by_solver
                .entry(solver.to_string())
                .or_default()
                .entry(vv.to_string())
                .or_default();
            vcell.total += 1;
            vcell.met += met;

            if let Some(vb) = verif_bucket(c) {
                let bcell = verif_by_solver
                    .entry(solver.to_string())
                    .or_default()
                    .entry(vb.to_string())
                    .or_default();
                bcell.total += 1;
                bcell.met += met;
            } else if vv == VV_VALIDATION {
                let ecell = val_by_solver.entry(solver.to_string()).or_default();
                ecell.total += 1;
                ecell.met += met;

                let tier = c
                    .get("val_tier")
                    .and_then(|x| x.as_str())
                    .filter(|x| !x.is_empty())
                    .unwrap_or(s_tier);
                if let Some(tc) = val_by_tier.get_mut(tier) {
                    tc.total += 1;
                    tc.met += met;
                }
                let split = c
                    .get("val_split")
                    .and_then(|x| x.as_str())
                    .filter(|x| !x.is_empty())
                    .unwrap_or(s_split);
                if let Some(sc) = val_by_split.get_mut(split) {
                    sc.total += 1;
                    sc.met += met;
                    let ssc = val_by_solver_split
                        .entry(solver.to_string())
                        .or_default()
                        .entry(split.to_string())
                        .or_default();
                    ssc.total += 1;
                    ssc.met += met;
                }
                let mlevel = c
                    .get("measurement_level")
                    .and_then(|x| x.as_str())
                    .filter(|x| !x.is_empty())
                    .unwrap_or(s_meas);
                if let Some(mc) = val_by_meas.get_mut(mlevel) {
                    mc.total += 1;
                    mc.met += met;
                    let smc = val_by_solver_meas
                        .entry(solver.to_string())
                        .or_default()
                        .entry(mlevel.to_string())
                        .or_default();
                    smc.total += 1;
                    smc.met += met;
                }
            }
        }
    }

    let mut totals: BTreeMap<&str, Tally> = REF_KINDS.iter().map(|&r| (r, Tally::default())).collect();
    for cells in by_solver.values() {
        for (rk, cell) in cells {
            if let Some(t) = totals.get_mut(rk.as_str()) {
                t.met += cell.met;
                t.total += cell.total;
            }
        }
    }

    let mut totals_by_vv: BTreeMap<&str, Tally> = VV_KINDS.iter().map(|&v| (v, Tally::default())).collect();
    for cells in vv_by_solver.values() {
        for (vk, cell) in cells {
            if let Some(t) = totals_by_vv.get_mut(vk.as_str()) {
                t.met += cell.met;
                t.total += cell.total;
            }
        }
    }

    let mut verif_totals: BTreeMap<&str, Tally> = VERIF_BUCKETS.iter().map(|&b| (b, Tally::default())).collect();
    for cells in verif_by_solver.values() {
        for (bk, cell) in cells {
            if let Some(t) = verif_totals.get_mut(bk.as_str()) {
                t.met += cell.met;
                t.total += cell.total;
            }
        }
    }

    let statuses = ["ok", "failed", "timeout", "skipped", "not_run"];
    let mut suite_counts: BTreeMap<&str, u64> = statuses.iter().map(|&st| (st, 0)).collect();
    let mut suites_by_vv: BTreeMap<&str, BTreeMap<&str, u64>> = VV_KINDS
        .iter()
        .map(|&vv| (vv, statuses.iter().map(|&st| (st, 0)).collect()))
        .collect();
    let mut suites_by_val_tier: BTreeMap<&str, BTreeMap<&str, u64>> = VAL_TIERS
        .iter()
        .map(|&t| (t, statuses.iter().map(|&st| (st, 0)).collect()))
        .collect();

    for s in suites {
        let svv = s.get("vv").and_then(|v| v.as_str()).unwrap_or(VV_CODE);
        let st = s
            .get("run")
            .and_then(|r| r.get("status"))
            .and_then(|v| v.as_str())
            .unwrap_or("not_run");
        if let Some(c) = suite_counts.get_mut(st) {
            *c += 1;
        }
        if let Some(m) = suites_by_vv.get_mut(svv)
            && let Some(c) = m.get_mut(st)
        {
            *c += 1;
        }
        let stier = s.get("val_tier").and_then(|v| v.as_str()).unwrap_or("");
        if svv == VV_VALIDATION
            && let Some(m) = suites_by_val_tier.get_mut(stier)
            && let Some(c) = m.get_mut(st)
        {
            *c += 1;
        }
    }

    let map2_json = |m: &BTreeMap<String, BTreeMap<String, Tally>>| -> Value {
        let mut out = Map::new();
        for (k, inner) in m {
            let mut im = Map::new();
            for (ik, t) in inner {
                im.insert(ik.clone(), t.to_json());
            }
            out.insert(k.clone(), Value::Object(im));
        }
        Value::Object(out)
    };
    let map1_str_json = |m: &BTreeMap<&str, Tally>| -> Value {
        let mut out = Map::new();
        for (&k, t) in m {
            out.insert(k.to_string(), t.to_json());
        }
        Value::Object(out)
    };
    let map1_own_json = |m: &BTreeMap<String, Tally>| -> Value {
        let mut out = Map::new();
        for (k, t) in m {
            out.insert(k.clone(), t.to_json());
        }
        Value::Object(out)
    };

    let mut v_by_solver_summary = Map::new();
    for (solver, vals) in &val_v_by_solver {
        let sp_map = val_v_by_solver_split.get(solver);
        let blind_vals = sp_map
            .and_then(|m| m.get(SPLIT_BLIND))
            .map(|v| v.as_slice())
            .unwrap_or(&[]);
        let calib_vals = sp_map
            .and_then(|m| m.get(SPLIT_CALIBRATION))
            .map(|v| v.as_slice())
            .unwrap_or(&[]);
        let mut entry = v_agg(vals).as_object().unwrap().clone();
        entry.insert("blind".to_string(), v_agg(blind_vals));
        entry.insert("calibration".to_string(), v_agg(calib_vals));
        v_by_solver_summary.insert(solver.clone(), Value::Object(entry));
    }

    let mut v_by_split_json = Map::new();
    for &sp in VAL_SPLITS {
        v_by_split_json.insert(sp.to_string(), v_agg(&val_v_by_split[sp]));
    }
    let mut v_metric_obj = v_agg(&val_v_all).as_object().unwrap().clone();
    v_metric_obj.insert("by_split".to_string(), Value::Object(v_by_split_json));
    v_metric_obj.insert("by_solver".to_string(), Value::Object(v_by_solver_summary));

    json!({
        "targets": map1_str_json(&totals),
        "targets_by_solver": map2_json(&by_solver),
        "targets_by_vv": map1_str_json(&totals_by_vv),
        "targets_by_vv_and_solver": map2_json(&vv_by_solver),
        "verification": {
            "totals": map1_str_json(&verif_totals),
            "by_solver": map2_json(&verif_by_solver),
        },
        "validation": {
            "total": totals_by_vv[VV_VALIDATION].to_json(),
            "by_solver": map1_own_json(&val_by_solver),
            "by_tier": map1_str_json(&val_by_tier),
            "by_split": map1_str_json(&val_by_split),
            "by_solver_split": map2_json(&val_by_solver_split),
            "by_measurement_level": map1_str_json(&val_by_meas),
            "by_solver_measurement_level": map2_json(&val_by_solver_meas),
            "v_metric": Value::Object(v_metric_obj),
        },
        "suites": suite_counts,
        "suites_by_vv": suites_by_vv,
        "suites_by_val_tier": suites_by_val_tier,
    })
}

pub fn build_scorecard(cfg: &Config) -> Result<Value, String> {
    let ctx = cfg.make_ctx()?;
    let suites: Vec<Value> = cfg
        .suites
        .iter()
        .map(|s| score_suite(cfg, s, &ctx))
        .collect();
    let summary = summarize(&suites);
    Ok(json!({
        "schema": SCHEMA,
        "summary": summary,
        "suites": suites,
    }))
}

// ---------------------------------------------------------------------------------------------
// Rendering (`validation/SCORECARD.md`)
// ---------------------------------------------------------------------------------------------

fn fmt_num(opt: Option<f64>) -> String {
    let Some(x) = opt else {
        return String::new();
    };
    if x == 0.0 {
        return "0".to_string();
    }
    let ax = x.abs();
    if !(1e-3..1e5).contains(&ax) {
        fmt_g(x, 3)
    } else {
        fmt_g(x, 4)
    }
}

fn fmt_err(c: &Value) -> String {
    let Some(e) = c.get("error").and_then(|v| v.as_f64()) else {
        return String::new();
    };
    let kind = c.get("kind").and_then(|v| v.as_str()).unwrap_or("");
    if kind == "abs" {
        return fmt_signed_g(e, 3);
    }
    let status = c.get("status").and_then(|v| v.as_str()).unwrap_or("");
    let digits = if status == "miss"
        && let Some(t) = c.get("target").and_then(|v| v.as_f64())
        && (round_half_even_1(100.0 * e.abs()) <= 100.0 * t)
    {
        2
    } else {
        1
    };
    format!("{:+.digits$}%", 100.0 * e)
}

fn round_half_even_1(x: f64) -> f64 {
    let scaled = x * 10.0;
    let r = scaled.round_ties_even();
    r / 10.0
}

fn fmt_target(c: &Value) -> String {
    let Some(t) = c.get("target").and_then(|v| v.as_f64()) else {
        return String::new();
    };
    let kind = c.get("kind").and_then(|v| v.as_str()).unwrap_or("");
    if kind == "rel" {
        return format!("±{}%", fmt_g(100.0 * t, 6));
    }
    if kind == "abs" {
        return format!("±{}", fmt_g(t, 6));
    }
    let op = c.get("op").and_then(|v| v.as_str()).unwrap_or("<=");
    format!("{} {}", if op == "<=" { "≤" } else { "≥" }, fmt_g(t, 6))
}

fn mark(status: &str) -> &'static str {
    match status {
        "met" => "met",
        "miss" => "**miss**",
        _ => "—",
    }
}

fn run_mark(status: &str) -> &'static str {
    match status {
        "ok" => "ran",
        "failed" => "**failed**",
        "timeout" => "**timed out**",
        "skipped" => "skipped",
        "not_run" => "not run",
        _ => "",
    }
}

fn md_cell(text: &str) -> String {
    text.lines().collect::<Vec<_>>().join(" ").replace('|', r"\|")
}

#[derive(PartialEq, Eq, Hash)]
struct CaseKey {
    label_base: String,
    ref_bits: Option<u64>,
    units: String,
    target_bits: Option<u64>,
    kind: String,
}

fn case_key(c: &Value) -> CaseKey {
    let label = c.get("label").and_then(|v| v.as_str()).unwrap_or("");
    let label_base = label.split(RUN_FAILED).next().unwrap_or(label).to_string();
    let ref_bits = c.get("reference").and_then(|v| v.as_f64()).map(|f| {
        if f == 0.0 { 0.0_f64.to_bits() } else { f.to_bits() }
    });
    let target_bits = c.get("target").and_then(|v| v.as_f64()).map(|f| {
        if f == 0.0 { 0.0_f64.to_bits() } else { f.to_bits() }
    });
    CaseKey {
        label_base,
        ref_bits,
        units: c.get("units").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        target_bits,
        kind: c.get("kind").and_then(|v| v.as_str()).unwrap_or("").to_string(),
    }
}

fn variant_groups<'a>(checks: &'a [Value]) -> Vec<Vec<&'a Value>> {
    let mut order: Vec<CaseKey> = Vec::new();
    let mut groups: HashMap<CaseKey, Vec<&'a Value>> = HashMap::new();
    for c in checks {
        if c.get("variant").and_then(|v| v.as_str()).is_some_and(|s| !s.is_empty()) {
            let k = case_key(c);
            if !groups.contains_key(&k) {
                order.push(CaseKey {
                    label_base: k.label_base.clone(),
                    ref_bits: k.ref_bits,
                    units: k.units.clone(),
                    target_bits: k.target_bits,
                    kind: k.kind.clone(),
                });
            }
            groups.entry(k).or_default().push(c);
        }
    }
    order.into_iter().filter_map(|k| groups.remove(&k)).collect()
}

fn e4_bound(c: &Value) -> String {
    let mut parts = Vec::new();
    let units = c.get("units").and_then(|v| v.as_str()).unwrap_or("");
    let kind = c.get("kind").and_then(|v| v.as_str()).unwrap_or("");
    for (key, tag) in [("e4_gci", "GCI"), ("e4_shift_spread", "shift")] {
        let Some(val) = c.get(key).and_then(|v| v.as_f64()) else {
            continue;
        };
        if kind == "rel" {
            parts.push(format!("{tag} ±{}%", fmt_num(Some(100.0 * val))));
        } else if units == "%" {
            parts.push(format!("{tag} ±{}%", fmt_num(Some(val))));
        } else if kind == "abs" && !units.is_empty() {
            parts.push(format!("{tag} ±{} {units}", fmt_num(Some(val))));
        } else {
            parts.push(format!("{tag} ±{}", fmt_num(Some(val))));
        }
    }
    parts.join("; ")
}

fn uncert_cell(c: &Value, key: &str) -> String {
    let Some(val) = c.get(key).and_then(|v| v.as_f64()) else {
        return String::new();
    };
    let units = c.get("units").and_then(|v| v.as_str()).unwrap_or("");
    let kind = c.get("kind").and_then(|v| v.as_str()).unwrap_or("");
    if kind == "rel" {
        return format!("±{}%", fmt_num(Some(100.0 * val)));
    }
    if units == "%" {
        return format!("±{}%", fmt_num(Some(val)));
    }
    if !units.is_empty() {
        return format!("±{} {units}", fmt_num(Some(val)));
    }
    format!("±{}", fmt_num(Some(val)))
}

fn v_cell(c: &Value) -> String {
    match c.get("v_metric").and_then(|v| v.as_f64()) {
        Some(vm) => format!("{vm:.3}"),
        None => String::new(),
    }
}

fn check_table(checks: &[Value]) -> Vec<String> {
    let mut out = Vec::new();
    let vv_set: HashSet<&str> = checks.iter().map(check_vv).collect();
    let mixed_vv = vv_set.len() > 1;
    let plain: Vec<&Value> = checks
        .iter()
        .filter(|c| c.get("variant").and_then(|v| v.as_str()).is_none_or(|s| s.is_empty()))
        .collect();

    if !plain.is_empty() {
        let has_e1 = plain.iter().any(|c| c.get("e1_uncert").is_some_and(|v| !v.is_null()));
        let has_uq = plain.iter().any(|c| c.get("uq_input_ci").is_some_and(|v| !v.is_null()));
        let has_v = plain.iter().any(|c| c.get("v_metric").is_some_and(|v| !v.is_null()));
        let has_e4 = plain.iter().any(|c| {
            c.get("e4_gci").is_some_and(|v| !v.is_null())
                || c.get("e4_shift_spread").is_some_and(|v| !v.is_null())
        });
        let mut cols = vec!["Check"];
        let mut align = vec!["---"];
        if mixed_vv {
            cols.push("V&V");
            align.push("---");
        }
        cols.extend(["Measured", "Reference"]);
        align.extend(["---:", "---:"]);
        if has_e1 {
            cols.push("E1 (±)");
            align.push("---:");
        }
        if has_uq {
            cols.push("UQ (±)");
            align.push("---:");
        }
        cols.push("Error");
        align.push("---:");
        if has_v {
            cols.push("V");
            align.push("---:");
        }
        cols.push("Target");
        align.push("---:");
        if has_e4 {
            cols.push("E4 bound");
            align.push("---:");
        }
        cols.push("");
        align.push("---");

        out.push(format!("| {} |", cols.join(" | ")));
        out.push(format!("|{}|", align.join("|")));

        for c in &plain {
            let units = c
                .get("units")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(|s| format!(" {s}"))
                .unwrap_or_default();
            let mut row = vec![md_cell(c.get("label").and_then(|v| v.as_str()).unwrap_or(""))];
            if mixed_vv {
                row.push(vv_short(check_vv(c)).to_string());
            }
            row.push(format!("{}{units}", fmt_num(c.get("measured").and_then(|v| v.as_f64()))));
            row.push(fmt_num(c.get("reference").and_then(|v| v.as_f64())));
            if has_e1 {
                row.push(uncert_cell(c, "e1_uncert"));
            }
            if has_uq {
                row.push(uncert_cell(c, "uq_input_ci"));
            }
            row.push(fmt_err(c));
            if has_v {
                row.push(v_cell(c));
            }
            row.push(fmt_target(c));
            if has_e4 {
                row.push(e4_bound(c));
            }
            row.push(mark(c.get("status").and_then(|v| v.as_str()).unwrap_or("")).to_string());
            out.push(format!("| {} |", row.join(" | ")));
        }
    }

    let groups = variant_groups(checks);
    if !groups.is_empty() {
        let mut variants: Vec<&str> = Vec::new();
        for g in &groups {
            for c in g {
                if let Some(v) = c.get("variant").and_then(|s| s.as_str())
                    && !variants.contains(&v)
                {
                    variants.push(v);
                }
            }
        }
        let has_e1_v = groups
            .iter()
            .flat_map(|g| g.iter())
            .any(|c| c.get("e1_uncert").is_some_and(|v| !v.is_null()));
        if !out.is_empty() {
            out.push(String::new());
        }
        out.push("One row per case, one column per pipeline: measured value, error, and continuous metric V against the reference. Bold misses the qualification gate.".to_string());
        out.push(String::new());

        let mut v_cols = vec!["Case".to_string()];
        let mut v_align = vec!["---"];
        if mixed_vv {
            v_cols.push("V&V".to_string());
            v_align.push("---");
        }
        v_cols.push("Reference".to_string());
        v_align.push("---:");
        if has_e1_v {
            v_cols.push("E1 (±)".to_string());
            v_align.push("---:");
        }
        v_cols.push("Target".to_string());
        v_align.push("---:");
        for &v in &variants {
            v_cols.push(md_cell(v));
            v_align.push("---:");
        }
        out.push(format!("| {} |", v_cols.join(" | ")));
        out.push(format!("|{}|", v_align.join("|")));

        for g in &groups {
            let mut by_variant: HashMap<&str, &Value> = HashMap::new();
            for &c in g {
                if let Some(v) = c.get("variant").and_then(|s| s.as_str()) {
                    by_variant.insert(v, c);
                }
            }
            let first = g[0];
            let units = first
                .get("units")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(|s| format!(" {s}"))
                .unwrap_or_default();
            let mut cells = Vec::new();
            for &v in &variants {
                match by_variant.get(v) {
                    None => cells.push(String::new()),
                    Some(c) if c.get("measured").and_then(|x| x.as_f64()).is_none() => {
                        cells.push("**failed**".to_string());
                    }
                    Some(c) => {
                        let e4 = e4_bound(c);
                        let v_str = match c.get("v_metric").and_then(|x| x.as_f64()) {
                            Some(vm) => format!("V={vm:.3}"),
                            None => String::new(),
                        };
                        let err_s = fmt_err(c);
                        let meta_parts: Vec<&str> = [err_s.as_str(), v_str.as_str(), e4.as_str()]
                            .into_iter()
                            .filter(|s| !s.is_empty())
                            .collect();
                        let m_str = fmt_num(c.get("measured").and_then(|x| x.as_f64()));
                        let text = if meta_parts.is_empty() {
                            m_str
                        } else {
                            format!("{m_str} ({})", meta_parts.join(", "))
                        };
                        if c.get("status").and_then(|s| s.as_str()) == Some("miss") {
                            cells.push(format!("**{text}**"));
                        } else {
                            cells.push(text);
                        }
                    }
                }
            }
            let label = first
                .get("label")
                .and_then(|s| s.as_str())
                .unwrap_or("")
                .split(RUN_FAILED)
                .next()
                .unwrap_or("");
            let mut row = vec![md_cell(label)];
            if mixed_vv {
                row.push(vv_short(check_vv(first)).to_string());
            }
            row.push(format!(
                "{}{units}",
                fmt_num(first.get("reference").and_then(|x| x.as_f64()))
            ));
            if has_e1_v {
                let e1_src = g
                    .iter()
                    .copied()
                    .find(|c| c.get("e1_uncert").is_some_and(|v| !v.is_null()))
                    .unwrap_or(first);
                row.push(uncert_cell(e1_src, "e1_uncert"));
            }
            row.push(fmt_target(first));
            row.extend(cells);
            out.push(format!("| {} |", row.join(" | ")));
        }
    }
    out
}

fn pipeline_rank(variant: &str) -> (usize, &str) {
    let idx = PIPELINE_ORDER
        .iter()
        .position(|&p| p == variant)
        .unwrap_or(PIPELINE_ORDER.len());
    (idx, variant)
}

#[derive(Clone, Debug)]
pub struct ClosureVariantStats {
    pub met: usize,
    pub failed: usize,
    pub median_abs_error: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct ClosureComparisonRow {
    pub suite: String,
    pub vv: String,
    pub variants: Vec<String>,
    pub cases: usize,
    pub compared: usize,
    pub by_variant: BTreeMap<String, ClosureVariantStats>,
}

pub fn closure_comparison(suites: &[Value]) -> Vec<ClosureComparisonRow> {
    let mut rows = Vec::new();
    for s in suites {
        let sid = s.get("id").and_then(|v| v.as_str()).unwrap_or("");
        let Some(checks) = s.get("checks").and_then(|v| v.as_array()) else {
            continue;
        };
        let mut set_order: Vec<(String, Vec<String>)> = Vec::new();
        let mut sets: HashMap<(String, Vec<String>), Vec<Vec<&Value>>> = HashMap::new();
        for g in variant_groups(checks) {
            if g.len() > 1
                && g.iter().all(|c| {
                    c.get("kind").and_then(|v| v.as_str()) == Some("rel")
                        && c.get("target").is_some_and(|v| !v.is_null())
                })
            {
                let vv = check_vv(g[0]).to_string();
                let mut vs: Vec<String> = g
                    .iter()
                    .filter_map(|c| c.get("variant").and_then(|v| v.as_str()).map(str::to_string))
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect();
                vs.sort_by(|a, b| pipeline_rank(a).cmp(&pipeline_rank(b)));
                let key = (vv, vs);
                if !sets.contains_key(&key) {
                    set_order.push(key.clone());
                }
                sets.entry(key).or_default().push(g);
            }
        }
        for key in set_order {
            let groups = &sets[&key];
            let complete: Vec<&Vec<&Value>> = groups
                .iter()
                .filter(|g| g.iter().all(|c| c.get("error").and_then(|v| v.as_f64()).is_some()))
                .collect();
            let mut by_variant = BTreeMap::new();
            for v in &key.1 {
                let mut errs: Vec<f64> = complete
                    .iter()
                    .flat_map(|g| g.iter())
                    .filter(|c| c.get("variant").and_then(|x| x.as_str()) == Some(v.as_str()))
                    .filter_map(|c| c.get("error").and_then(|x| x.as_f64()).map(f64::abs))
                    .collect();
                errs.sort_by(|a, b| a.total_cmp(b));
                let med = if errs.is_empty() {
                    None
                } else {
                    let mid = errs.len() / 2;
                    if errs.len() % 2 == 1 {
                        Some(errs[mid])
                    } else {
                        Some(0.5 * (errs[mid - 1] + errs[mid]))
                    }
                };
                let met = groups
                    .iter()
                    .flat_map(|g| g.iter())
                    .filter(|c| {
                        c.get("variant").and_then(|x| x.as_str()) == Some(v.as_str())
                            && c.get("status").and_then(|x| x.as_str()) == Some("met")
                    })
                    .count();
                let failed = groups
                    .iter()
                    .flat_map(|g| g.iter())
                    .filter(|c| {
                        c.get("variant").and_then(|x| x.as_str()) == Some(v.as_str())
                            && c.get("error").and_then(|x| x.as_f64()).is_none()
                    })
                    .count();
                by_variant.insert(
                    v.clone(),
                    ClosureVariantStats {
                        met,
                        failed,
                        median_abs_error: med,
                    },
                );
            }
            rows.push(ClosureComparisonRow {
                suite: sid.to_string(),
                vv: key.0,
                variants: key.1,
                cases: groups.len(),
                compared: complete.len(),
                by_variant,
            });
        }
    }
    rows
}

fn miss_size(c: &Value) -> f64 {
    let kind = c.get("kind").and_then(|v| v.as_str()).unwrap_or("");
    let got = if kind == "bound" {
        c.get("measured").and_then(|v| v.as_f64())
    } else {
        Some(c.get("error").and_then(|v| v.as_f64()).unwrap_or(0.0).abs())
    };
    let t = c.get("target").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let Some(g) = got else {
        return f64::INFINITY;
    };
    if t == 0.0 {
        return f64::INFINITY;
    }
    if c.get("op").and_then(|v| v.as_str()) == Some("<=") {
        g / t
    } else {
        t / g.max(1e-300)
    }
}

fn format_run_counts(counts: &Value) -> String {
    let parts: Vec<String> = [
        ("ok", "ran clean"),
        ("failed", "failed"),
        ("timeout", "timed out"),
        ("skipped", "skipped"),
        ("not_run", "not yet run"),
    ]
    .into_iter()
    .filter_map(|(st, label)| {
        let n = counts.get(st).and_then(|v| v.as_u64()).unwrap_or(0);
        if n > 0 { Some(format!("{n} {label}")) } else { None }
    })
    .collect();
    if parts.is_empty() {
        "none".to_string()
    } else {
        parts.join(", ")
    }
}

pub fn render(card: &Value) -> Result<String, String> {
    let schema_ver = card.get("schema").and_then(|v| v.as_i64()).unwrap_or(1);
    if schema_ver < SCHEMA {
        return Err(format!(
            "validation/scorecard.json has schema {schema_ver} (< {SCHEMA}); run `bazel run //crates/lam-scorecard:scorecard -- score` to regenerate it before rendering."
        ));
    }
    let mut lines: Vec<String> = Vec::new();
    let summary = &card["summary"];
    let suites = card["suites"].as_array().ok_or("missing suites array")?;

    lines.push("# Verification & validation scorecard".to_string());
    lines.push(String::new());
    lines.push("<!-- Generated by `bazel run //crates/lam-scorecard:scorecard -- render` from validation/scorecard.json. Do not edit by hand. -->".to_string());
    lines.push(String::new());
    lines.push(
        "Every number here was measured by a validation runner (`lamx validate` or `scripts/`) and scored against a reference. \
Re-run with `bazel run //crates/lam-scorecard:scorecard -- all` (see [README](README.md#scorecard)); \
`bazel run //crates/lam-scorecard:scorecard -- stale` lists suites whose solver sources have changed since they were measured."
            .to_string(),
    );
    lines.push(String::new());
    lines.push(
        "Following Oberkampf & Trucano (2002, SAND2002-0529 / AIAA G-077-1998), discrepancy against nature decomposes as \
$\\Delta = E_1 + E_2 + E_3 + E_4$. **Verification** (*solving the equations right*) bounds discrete formulation, code, \
and numerical solution errors ($E_3, E_4$) via exact analytical solutions, DNS, grid convergence, parity, and cross-code \
comparisons (OpenFOAM, Capytaine, strip theory). **Empirical validation** (*solving the right equations*) compares against \
**physical experiments only** ($E_1$) to assess physical model fidelity ($E_2$)."
            .to_string(),
    );
    lines.push(String::new());
    lines.push(
        "**Validation metrics vs. qualification gates (Oberkampf & Trucano §§4.6–4.7):** \
The **continuous validation metric $V \\in [0, 1]$** (`crates/lam-vv/src/vv_metrics.rs`, Eq. 16/18/22: $V = 1 - \\tanh(|e|)$ averaged without \
sign cancellation; $V = 1$ perfect match, $V \\to 0$ large discrepancy) measures quantitative model-vs-reference agreement alongside \
deterministic numerical bounds ($E_4$) and experimental uncertainty ($E_1$) as the 3-part `(E4, E1, V)` tuple. \
A **target / qualification gate** (`validation/baselines.json`) is a separate binary engineering-adequacy goal (`met` / `miss`), \
not a regression bound. Runner exit codes and `Regression log pass / fail` lines enforce stability against recorded regression bounds. \
Rows marked — are reported without a qualification gate."
            .to_string(),
    );
    lines.push(String::new());

    // --- Summary ---
    lines.push("## Summary".to_string());
    lines.push(String::new());
    lines.push("### Verification (Code & Solution Verification — $E_3, E_4$)".to_string());
    lines.push(String::new());
    lines.push(
        "Checks against exact analytical solutions, spectral DNS, cross-code references (OpenFOAM v2512, Capytaine, strip theory), \
and spatial/temporal grid-convergence order. Cross-code comparisons test consistency between implementations and are counted \
under verification, not empirical validation."
            .to_string(),
    );
    lines.push(String::new());

    let verif = &summary["verification"];
    lines.push("| Solver | Analytic / DNS (Code) | Cross-code (Code) | Convergence (Solution) |".to_string());
    lines.push("|---|---:|---:|---:|".to_string());
    for &(solver, title) in SOLVER_ORDER {
        if solver == "multi" {
            continue;
        }
        let Some(cells) = verif["by_solver"].get(solver).and_then(|v| v.as_object()) else {
            continue;
        };
        if cells.is_empty() {
            continue;
        }
        let row: Vec<String> = VERIF_BUCKETS
            .iter()
            .map(|&b| match cells.get(b) {
                Some(c) => format!("{} / {}", c["met"], c["total"]),
                None => String::new(),
            })
            .collect();
        lines.push(format!("| {title} | {} |", row.join(" | ")));
    }
    let vt = &verif["totals"];
    let vt_row: Vec<String> = VERIF_BUCKETS
        .iter()
        .map(|&b| format!("**{} / {}**", vt[b]["met"], vt[b]["total"]))
        .collect();
    lines.push(format!("| **All verification** | {} |", vt_row.join(" | ")));
    lines.push(String::new());
    let sbv = &summary["suites_by_vv"];
    lines.push(format!(
        "Verification suites — Code verification: {}; Solution verification: {}.",
        format_run_counts(&sbv[VV_CODE]),
        format_run_counts(&sbv[VV_SOLUTION]),
    ));
    lines.push(String::new());

    lines.push("### Empirical Validation (Physical Experiments — $E_1, E_2$)".to_string());
    lines.push(String::new());
    lines.push(
        "Checks against physical towing-tank, water-tunnel, wind-tunnel, drop-test, and sea-trial measurements only, \
separated into **Blind validation (held-out)** (frozen parameters never tuned to the dataset) and **Calibration / dev** \
(used during model/closure development; see [`CALIBRATION_MANIFEST.md`](CALIBRATION_MANIFEST.md)). \
`Mean V (n)` averages continuous Eq. (16) $V$ across all measured-vs-reference empirical checks with a physical scale \
(excluding bound-only diagnostics and unscaled absolute `info` rows; multi-variant closures contribute one row per pipeline)."
            .to_string(),
    );
    lines.push(String::new());

    let val = &summary["validation"];
    let by_ss = &val["by_solver_split"];
    let by_sp = &val["by_split"];
    let v_meta = &val["v_metric"];
    let v_by_solver = &v_meta["by_solver"];
    lines.push("| Solver | Blind validation (held-out) | Calibration / dev | All Lab / EFD | Mean V (n) |".to_string());
    lines.push("|---|---:|---:|---:|---:|".to_string());
    for &(solver, title) in SOLVER_ORDER {
        if solver == "multi" {
            continue;
        }
        let Some(cell) = val["by_solver"].get(solver).filter(|v| !v.is_null()) else {
            continue;
        };
        let scells = by_ss.get(solver);
        let b_str = scells
            .and_then(|m| m.get(SPLIT_BLIND))
            .map(|c| format!("{} / {}", c["met"], c["total"]))
            .unwrap_or_default();
        let c_str = scells
            .and_then(|m| m.get(SPLIT_CALIBRATION))
            .map(|c| format!("{} / {}", c["met"], c["total"]))
            .unwrap_or_default();
        let v_str = v_by_solver
            .get(solver)
            .and_then(|vi| {
                let mean = vi.get("mean")?.as_f64()?;
                let n = vi.get("n")?.as_u64()?;
                Some(format!("{mean:.3} ({n})"))
            })
            .unwrap_or_default();
        lines.push(format!(
            "| {title} | {b_str} | {c_str} | {} / {} | {v_str} |",
            cell["met"], cell["total"]
        ));
    }
    let bt_m = by_sp[SPLIT_BLIND]["met"].as_u64().unwrap_or(0);
    let bt_t = by_sp[SPLIT_BLIND]["total"].as_u64().unwrap_or(0);
    let ct_m = by_sp[SPLIT_CALIBRATION]["met"].as_u64().unwrap_or(0);
    let ct_t = by_sp[SPLIT_CALIBRATION]["total"].as_u64().unwrap_or(0);
    let v_all_str = v_meta
        .get("mean")
        .and_then(|v| v.as_f64())
        .map(|m| format!("**{m:.3} ({})**", v_meta["n"].as_u64().unwrap_or(0)))
        .unwrap_or_default();
    lines.push(format!(
        "| **All empirical validation** | **{bt_m} / {bt_t}** | **{ct_m} / {ct_t}** | **{} / {}** | {v_all_str} |",
        val["total"]["met"], val["total"]["total"]
    ));
    lines.push(String::new());

    let by_tier = &val["by_tier"];
    let svt = &summary["suites_by_val_tier"];
    lines.push("#### Empirical validation by Oberkampf & Trucano 4-tier hierarchy ([`VV_HIERARCHY.md`](VV_HIERARCHY.md))".to_string());
    lines.push(String::new());
    lines.push("| Validation tier | Suites | Lab / EFD targets met |".to_string());
    lines.push("|---|---|---:|".to_string());
    for &tier in VAL_TIERS {
        let tm = by_tier[tier]["met"].as_u64().unwrap_or(0);
        let tt = by_tier[tier]["total"].as_u64().unwrap_or(0);
        let t_suites = format_run_counts(&svt[tier]);
        lines.push(format!("| {} | {t_suites} | {tm} / {tt} |", val_tier_label(tier)));
    }
    lines.push(String::new());

    let by_meas = &val["by_measurement_level"];
    let by_sm = &val["by_solver_measurement_level"];
    lines.push("#### Empirical validation by measurement specificity (Oberkampf & Trucano §4.3 Guideline 5)".to_string());
    lines.push(String::new());
    let m_headers: Vec<&str> = MEAS_LEVELS.iter().map(|&m| meas_level_short(m)).collect();
    lines.push(format!("| Solver | {} |", m_headers.join(" | ")));
    lines.push(format!("|---|{}", "---:|".repeat(MEAS_LEVELS.len())));
    for &(solver, title) in SOLVER_ORDER {
        if solver == "multi" {
            continue;
        }
        let Some(mcells) = by_sm.get(solver).and_then(|v| v.as_object()) else {
            continue;
        };
        if mcells.is_empty() {
            continue;
        }
        let row: Vec<String> = MEAS_LEVELS
            .iter()
            .map(|&m| match mcells.get(m) {
                Some(c) => format!("{} / {}", c["met"], c["total"]),
                None => String::new(),
            })
            .collect();
        lines.push(format!("| {title} | {} |", row.join(" | ")));
    }
    let m_tot_row: Vec<String> = MEAS_LEVELS
        .iter()
        .map(|&m| {
            format!(
                "**{} / {}**",
                by_meas[m]["met"].as_u64().unwrap_or(0),
                by_meas[m]["total"].as_u64().unwrap_or(0)
            )
        })
        .collect();
    lines.push(format!("| **All empirical validation** | {} |", m_tot_row.join(" | ")));
    lines.push(String::new());
    lines.push(format!("Empirical validation suites: {}.", format_run_counts(&sbv[VV_VALIDATION])));
    lines.push(String::new());
    lines.push(format!("All suites combined: {}.", format_run_counts(&summary["suites"])));
    lines.push(String::new());

    // --- Suite status ---
    lines.push("## Suites".to_string());
    lines.push(String::new());
    lines.push(
        "`+` after a commit: the suite's runner or solver sources had edits not yet in that commit when it was measured. \
`scorecard stale` compares content, not commits, so it stays correct either way. \
`Regression log pass / fail` reflects runner stability checks; `Qualification gates` reflects binary accuracy goals; \
`Mean V` reports the empirical-only continuous metric for empirical validation suites and the verification metric for verification suites."
            .to_string(),
    );
    lines.push(String::new());
    lines.push("| Suite | V&V | Runner | Run | Wall time | Regression log pass / fail | Qualification gates | Mean V | Measured at |".to_string());
    lines.push("|---|---|---|---|---:|---:|---:|---:|---|".to_string());
    for s in suites {
        let sid = s["id"].as_str().unwrap_or("");
        let run = &s["run"];
        let checks = s["checks"].as_array().map(|a| a.as_slice()).unwrap_or(&[]);
        let scored: Vec<&Value> = checks
            .iter()
            .filter(|c| c.get("status").and_then(|v| v.as_str()) != Some("info"))
            .collect();
        let met = scored
            .iter()
            .filter(|c| c.get("status").and_then(|v| v.as_str()) == Some("met"))
            .count();
        let when = match run.get("git_sha").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
            Some(sha) => {
                let date = run
                    .get("started_utc")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let d10 = date.get(..10).unwrap_or(date);
                let s7 = sha.get(..7).unwrap_or(sha);
                let plus = if run.get("sources_dirty").and_then(|v| v.as_bool()).unwrap_or(false) {
                    "+"
                } else {
                    ""
                };
                format!("{d10} at `{s7}`{plus}")
            }
            None => String::new(),
        };
        let wall = match run.get("wall_s").and_then(|v| v.as_f64()) {
            Some(w) => format!("{w:.0} s"),
            None => String::new(),
        };
        let sl = &s["status_lines"];
        let p_n = sl.get("pass").and_then(|v| v.as_u64()).unwrap_or(0);
        let f_n = sl.get("fail").and_then(|v| v.as_u64()).unwrap_or(0);
        let line_cell = if p_n > 0 || f_n > 0 {
            format!("{p_n} / {f_n}")
        } else {
            String::new()
        };
        let svv = s.get("vv").and_then(|v| v.as_str()).unwrap_or(VV_CODE);
        let vv_cell = vv_short(svv);
        let vm_d = s.get("validation_metrics");
        let vm_s = if svv == VV_VALIDATION {
            vm_d.and_then(|m| m.get("v_emp_mean").and_then(|v| v.as_f64()))
                .or_else(|| vm_d.and_then(|m| m.get("v_mean").and_then(|v| v.as_f64())))
        } else {
            vm_d.and_then(|m| m.get("v_mean").and_then(|v| v.as_f64()))
        };
        let v_cell = match vm_s {
            Some(v) => format!("{v:.3}"),
            None => String::new(),
        };
        let gates_cell = if scored.is_empty() {
            String::new()
        } else {
            format!("{met} / {}", scored.len())
        };
        let script = s.get("script").and_then(|v| v.as_str()).unwrap_or("");
        let rstat = run.get("status").and_then(|v| v.as_str()).unwrap_or("");
        lines.push(format!(
            "| [{sid}](#{sid}) | {vv_cell} | `{script}` | {} | {wall} | {line_cell} | {gates_cell} | {v_cell} | {when} |",
            run_mark(rstat)
        ));
    }
    lines.push(String::new());

    // --- Pipelines compared ---
    let comparison = closure_comparison(suites);
    if !comparison.is_empty() {
        lines.push("## Pipelines compared".to_string());
        lines.push(String::new());
        lines.push(
            "Cases a suite ran with more than one turbulence closure or interface scheme. Each cell is targets met out of the cases run, \
then the median absolute error over the cases where every pipeline in that row produced a number."
                .to_string(),
        );
        lines.push(String::new());
        let mut columns: Vec<String> = comparison
            .iter()
            .flat_map(|r| r.variants.iter().cloned())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        columns.sort_by(|a, b| pipeline_rank(a).cmp(&pipeline_rank(b)));
        lines.push(format!("| Suite | V&V | Cases | {} |", columns.join(" | ")));
        lines.push(format!("|---|---|---:|{}", "---:|".repeat(columns.len())));
        for r in &comparison {
            let cells: Vec<String> = columns
                .iter()
                .map(|v| match r.by_variant.get(v) {
                    None => String::new(),
                    Some(b) => {
                        let mut cell = format!("{} / {}", b.met, r.cases);
                        if let Some(med) = b.median_abs_error {
                            cell.push_str(&format!(" · {:.1}%", 100.0 * med));
                        }
                        if b.failed > 0 {
                            cell.push_str(&format!(" · {} failed", b.failed));
                        }
                        cell
                    }
                })
                .collect();
            lines.push(format!(
                "| [{}](#{}) | {} | {} | {} |",
                r.suite,
                r.suite,
                vv_short(&r.vv),
                r.cases,
                cells.join(" | ")
            ));
        }
        lines.push(String::new());
    }

    // --- Missed targets ---
    let mut misses: Vec<(&Value, &Value)> = Vec::new();
    for s in suites {
        if let Some(checks) = s.get("checks").and_then(|v| v.as_array()) {
            for c in checks {
                if c.get("status").and_then(|v| v.as_str()) == Some("miss") {
                    misses.push((s, c));
                }
            }
        }
    }
    lines.push("## Missed targets".to_string());
    lines.push(String::new());
    if !misses.is_empty() {
        lines.push(format!(
            "{} in all, largest overshoot first. The ratio is how many times past its target the measurement is.",
            misses.len()
        ));
        lines.push(String::new());
        lines.push("| Suite | V&V | Check | Measured | Reference | Error | Target | × target |".to_string());
        lines.push("|---|---|---|---:|---:|---:|---:|---:|".to_string());
        // Stable sort descending by miss_size (matching Python Timsort stability).
        misses.sort_by(|a, b| (-miss_size(a.1)).total_cmp(&(-miss_size(b.1))));
        for &(s, c) in misses.iter().take(MAX_GAP_ROWS) {
            let sid = s["id"].as_str().unwrap_or("");
            let base_lbl = c.get("label").and_then(|v| v.as_str()).unwrap_or("");
            let full_lbl = match c.get("variant").and_then(|v| v.as_str()).filter(|v| !v.is_empty()) {
                Some(v) => format!("{base_lbl} ({v})"),
                None => base_lbl.to_string(),
            };
            lines.push(format!(
                "| [{sid}](#{sid}) | {} | {} | {} | {} | {} | {} | {:.1} |",
                vv_short(check_vv(c)),
                md_cell(&full_lbl),
                fmt_num(c.get("measured").and_then(|v| v.as_f64())),
                fmt_num(c.get("reference").and_then(|v| v.as_f64())),
                fmt_err(c),
                fmt_target(c),
                miss_size(c),
            ));
        }
        if misses.len() > MAX_GAP_ROWS {
            lines.push(String::new());
            lines.push(format!(
                "{} smaller misses are not listed here; each is marked in its suite's table below.",
                misses.len() - MAX_GAP_ROWS
            ));
        }
    } else {
        lines.push("None.".to_string());
    }
    lines.push(String::new());

    // --- Per suite ---
    lines.push("## Results by suite".to_string());
    for s in suites {
        let sid = s["id"].as_str().unwrap_or("");
        let title = s["title"].as_str().unwrap_or("");
        let svv = s.get("vv").and_then(|v| v.as_str()).unwrap_or(VV_CODE);
        let run = &s["run"];
        lines.push(String::new());
        lines.push(format!("### {sid}"));
        lines.push(String::new());
        lines.push(format!("{title}. *(Primary category: **{}**)*", vv_label(svv)));
        lines.push(String::new());

        if let Some(vm) = s.get("validation_metrics").filter(|v| v.get("v_mean").and_then(|x| x.as_f64()).is_some()) {
            let mut tuple_parts = Vec::new();
            if svv == VV_VALIDATION
                && let Some(vem) = vm.get("v_emp_mean").and_then(|v| v.as_f64())
            {
                let vemin = vm["v_emp_min"].as_f64().unwrap_or(0.0);
                let ne = vm["n_emp_v"].as_u64().unwrap_or(0);
                tuple_parts.push(format!("V_emp = **{vem:.3}** (min {vemin:.3}, n = {ne})"));
                if let Some(vvm) = vm.get("v_verif_mean").and_then(|v| v.as_f64()) {
                    let nv = vm["n_verif_v"].as_u64().unwrap_or(0);
                    tuple_parts.push(format!("V_verif = {vvm:.3} (n = {nv})"));
                }
            } else {
                let vmean = vm["v_mean"].as_f64().unwrap_or(0.0);
                let vmin = vm["v_min"].as_f64().unwrap_or(0.0);
                let nv = vm["n_v"].as_u64().unwrap_or(0);
                tuple_parts.push(format!("V = **{vmean:.3}** (min {vmin:.3}, n = {nv})"));
            }
            if let Some(e1m) = vm.get("e1_max_rel").and_then(|v| v.as_f64()) {
                tuple_parts.push(format!("E1 max ±{}%", fmt_num(Some(100.0 * e1m))));
            }
            if let Some(e4m) = vm.get("e4_max_rel").and_then(|v| v.as_f64()) {
                tuple_parts.push(format!("E4 max ±{}%", fmt_num(Some(100.0 * e4m))));
            }
            lines.push(format!(
                "Validation metric & error tuple `(E4, E1, V)`: {}.",
                tuple_parts.join(" · ")
            ));
            lines.push(String::new());
        }

        let rstat = run.get("status").and_then(|v| v.as_str()).unwrap_or("");
        if rstat == "not_run" {
            lines.push("Not yet run.".to_string());
            continue;
        }
        if rstat == "skipped" {
            let reason = run.get("skip_reason").and_then(|v| v.as_str()).unwrap_or("");
            lines.push(format!("Skipped: {reason}."));
            continue;
        }
        let cmd = run.get("command").and_then(|v| v.as_str()).unwrap_or("");
        lines.push(format!("`{cmd}`"));
        lines.push(String::new());
        if rstat != "ok" {
            let ec = match run.get("exit_code") {
                Some(Value::Number(n)) => n.to_string(),
                _ => "None".to_string(),
            };
            lines.push(format!(
                "**The runner {}** (exit code {ec}), so the numbers below may be incomplete.",
                run_mark(rstat).trim_matches('*')
            ));
            lines.push(String::new());
            if let Some(tail) = s.get("log_tail").and_then(|v| v.as_array()).filter(|a| !a.is_empty()) {
                lines.push("```text".to_string());
                for ln in tail {
                    lines.push(ln.as_str().unwrap_or("").to_string());
                }
                lines.push("```".to_string());
                lines.push(String::new());
            }
        }
        if let Some(err) = s.get("extract_error").and_then(|v| v.as_str()) {
            lines.push(format!("**Results could not be read:** {err}"));
            lines.push(String::new());
        }
        let sl = &s["status_lines"];
        if let Some(failing) = sl.get("failing").and_then(|v| v.as_array()).filter(|a| !a.is_empty()) {
            lines.push("Log lines the runner marked as failing:".to_string());
            lines.push(String::new());
            for f in failing {
                lines.push(format!("- {}", f.as_str().unwrap_or("")));
            }
            lines.push(String::new());
        }
        let checks = s.get("checks").and_then(|v| v.as_array()).map(|a| a.as_slice()).unwrap_or(&[]);
        if !checks.is_empty() {
            lines.extend(check_table(checks));
        } else {
            let p_n = sl.get("pass").and_then(|v| v.as_u64()).unwrap_or(0);
            let f_n = sl.get("fail").and_then(|v| v.as_u64()).unwrap_or(0);
            if p_n > 0 || f_n > 0 {
                lines.push(format!(
                    "No structured results yet; this suite is tracked by its exit code and its log: {p_n} checks passed, {f_n} failed."
                ));
            } else {
                lines.push("No structured results yet; this suite is tracked by its exit code only.".to_string());
            }
        }
    }
    lines.push(String::new());
    Ok(lines.join("\n"))
}

fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

fn html_solver_title(title: &str) -> String {
    let mut out = String::with_capacity(title.len() + 16);
    let mut in_code = false;
    for ch in title.chars() {
        if ch == '`' {
            if in_code {
                out.push_str("</code>");
            } else {
                out.push_str("<code>");
            }
            in_code = !in_code;
        } else {
            match ch {
                '&' => out.push_str("&amp;"),
                '<' => out.push_str("&lt;"),
                '>' => out.push_str("&gt;"),
                '"' => out.push_str("&quot;"),
                _ => out.push(ch),
            }
        }
    }
    out
}

fn fmt_html_v_cell(vals: &[f64], bold: bool) -> String {
    if vals.is_empty() {
        return r#"<td class="num v-empty">&mdash;</td>"#.to_string();
    }
    let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
    let cls = if mean >= 0.90 {
        "v-hi"
    } else if mean >= 0.80 {
        "v-mid"
    } else {
        "v-lo"
    };
    let n = vals.len();
    if bold {
        format!(r#"<td class="num {cls}"><strong>{mean:.3}</strong> <span class="vn">({n})</span></td>"#)
    } else {
        format!(r#"<td class="num {cls}">{mean:.3} <span class="vn">({n})</span></td>"#)
    }
}

fn fmt_html_tally_cell(t: Option<&Value>, bold: bool) -> String {
    let Some(c) = t else {
        return r#"<td class="num v-empty">&mdash;</td>"#.to_string();
    };
    let met = c.get("met").and_then(|v| v.as_u64()).unwrap_or(0);
    let tot = c.get("total").and_then(|v| v.as_u64()).unwrap_or(0);
    if tot == 0 {
        return r#"<td class="num v-empty">&mdash;</td>"#.to_string();
    }
    if bold {
        format!(r#"<td class="num"><strong>{met} / {tot}</strong></td>"#)
    } else {
        format!(r#"<td class="num">{met} / {tot}</td>"#)
    }
}

/// Renders standalone flat plain-page `docs/scorecard.html` from `validation/scorecard.json`.
pub fn render_html(card: &Value) -> Result<String, String> {
    let schema_ver = card.get("schema").and_then(|v| v.as_i64()).unwrap_or(1);
    if schema_ver < SCHEMA {
        return Err(format!(
            "validation/scorecard.json has schema {schema_ver} (< {SCHEMA}); run `bazel run //crates/lam-scorecard:scorecard -- score` to regenerate it before rendering."
        ));
    }
    let summary = &card["summary"];
    let suites = card["suites"].as_array().ok_or("missing suites array")?;

    // Aggregate continuous V across empirical splits, measurement levels, and verification buckets.
    let mut emp_v_all: Vec<f64> = Vec::new();
    let mut emp_v_by_solver: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut emp_v_by_split: BTreeMap<&str, Vec<f64>> =
        VAL_SPLITS.iter().map(|&s| (s, Vec::new())).collect();
    let mut emp_v_by_solver_split: BTreeMap<String, BTreeMap<String, Vec<f64>>> = BTreeMap::new();
    let mut emp_v_by_meas: BTreeMap<&str, Vec<f64>> =
        MEAS_LEVELS.iter().map(|&m| (m, Vec::new())).collect();
    let mut emp_v_by_solver_meas: BTreeMap<String, BTreeMap<String, Vec<f64>>> = BTreeMap::new();

    let mut ver_v_by_bucket: BTreeMap<&str, Vec<f64>> =
        VERIF_BUCKETS.iter().map(|&b| (b, Vec::new())).collect();
    let mut ver_v_by_solver_bucket: BTreeMap<String, BTreeMap<String, Vec<f64>>> = BTreeMap::new();

    for s in suites {
        let s_solver = s.get("solver").and_then(|v| v.as_str()).unwrap_or("");
        let s_split = s.get("val_split").and_then(|v| v.as_str()).unwrap_or("");
        let s_meas = s.get("measurement_level").and_then(|v| v.as_str()).unwrap_or("");
        let Some(checks) = s.get("checks").and_then(|v| v.as_array()) else {
            continue;
        };
        for c in checks {
            let solver = c.get("solver").and_then(|v| v.as_str()).unwrap_or(s_solver);
            let vv = check_vv(c);
            let vm = c
                .get("v_metric")
                .and_then(|v| v.as_f64())
                .or_else(|| check_validation_metric(c));
            let Some(v) = vm.filter(|x| x.is_finite()) else {
                continue;
            };
            if vv == VV_VALIDATION {
                emp_v_all.push(v);
                emp_v_by_solver.entry(solver.to_string()).or_default().push(v);
                let split_v = c
                    .get("val_split")
                    .and_then(|x| x.as_str())
                    .filter(|x| !x.is_empty())
                    .unwrap_or(s_split);
                if let Some(vec) = emp_v_by_split.get_mut(split_v) {
                    vec.push(v);
                    emp_v_by_solver_split
                        .entry(solver.to_string())
                        .or_default()
                        .entry(split_v.to_string())
                        .or_default()
                        .push(v);
                }
                let meas_v = c
                    .get("measurement_level")
                    .and_then(|x| x.as_str())
                    .filter(|x| !x.is_empty())
                    .unwrap_or(s_meas);
                if let Some(vec) = emp_v_by_meas.get_mut(meas_v) {
                    vec.push(v);
                    emp_v_by_solver_meas
                        .entry(solver.to_string())
                        .or_default()
                        .entry(meas_v.to_string())
                        .or_default()
                        .push(v);
                }
            } else if let Some(vb) = verif_bucket(c)
                && let Some(vec) = ver_v_by_bucket.get_mut(vb)
            {
                vec.push(v);
                ver_v_by_solver_bucket
                    .entry(solver.to_string())
                    .or_default()
                    .entry(vb.to_string())
                    .or_default()
                    .push(v);
            }
        }
    }

    let val = &summary["validation"];
    let verif = &summary["verification"];
    let overall_v_str = if emp_v_all.is_empty() {
        "&mdash;".to_string()
    } else {
        let m = emp_v_all.iter().sum::<f64>() / (emp_v_all.len() as f64);
        format!("{m:.3} (n = {})", emp_v_all.len())
    };
    let emp_met = val["total"]["met"].as_u64().unwrap_or(0);
    let emp_tot = val["total"]["total"].as_u64().unwrap_or(0);
    let blind_vals = emp_v_by_split.get(SPLIT_BLIND).map(|v| v.as_slice()).unwrap_or(&[]);
    let blind_v_str = if blind_vals.is_empty() {
        "&mdash;".to_string()
    } else {
        let m = blind_vals.iter().sum::<f64>() / (blind_vals.len() as f64);
        format!("{m:.3} (n = {})", blind_vals.len())
    };

    let suite_count = suites.len();
    let mut out = String::with_capacity(32 * 1024);
    out.push_str(
r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mean V Validation Scorecard — Laminate Physics Wiki</title>
<link rel="stylesheet" href="wiki.css">
<style>
  .v-hi { color: var(--ok-fg); }
  .v-mid { color: var(--ink); }
  .v-lo { color: var(--warn-fg); }
  .v-empty { color: var(--ink-subtle); }
  .vn { font-size: 11.5px; color: var(--ink-muted); font-weight: 400; }
  .tot-row td { border-top: 2px solid var(--accent-line); font-weight: 600; background: var(--bg-subtle); }
  .st-ok { color: var(--ok-fg); font-weight: 600; }
  .st-bad { color: var(--bad-fg); font-weight: 600; }
  .st-mut { color: var(--ink-muted); }
  table.wikitable.scorecard-table { font-size: 13px; }
  table.wikitable.scorecard-table th,
  table.wikitable.scorecard-table td { padding: 5px 7px; }
</style>
</head>
<body>
<!-- Generated by `bazel run //crates/lam-scorecard:scorecard -- render` from validation/scorecard.json. Do not edit by hand. -->

<header class="wiki-header">
  <div class="wiki-header-inner">
    <a class="wiki-wordmark" href="index.html">
      <strong>Laminate Physics</strong>
      <span>Hydrodynamics Wiki</span>
    </a>
    <div class="wiki-search-wrap" role="search">
      <input id="wiki-search" class="wiki-search-input" type="search" placeholder="Search wiki articles…" autocomplete="off" aria-label="Search wiki">
      <span class="wiki-search-kbd" aria-hidden="true">/</span>
      <div id="wiki-search-results" class="wiki-search-results" role="listbox"></div>
    </div>
    <nav class="wiki-top-links" aria-label="Project links">
      <a href="results.html">3D Results</a>
      <a href="scorecard.html" class="active" aria-current="page">Scorecard</a>
      <a href="sdf-brick-explorer.html">SDF Explorer</a>
      <a class="external" href="https://github.com/electricshipwrights/laminate-physics" target="_blank" rel="noopener">GitHub</a>
      <button id="wiki-theme-toggle" class="theme-btn" type="button" aria-label="Toggle color theme">Dark</button>
    </nav>
  </div>
</header>

<div class="wiki-shell">
  <aside class="wiki-sidebar" aria-label="Navigation">
    <div class="sidebar-section">
      <div class="sidebar-heading">Contents</div>
      <ul class="toc-list">
        <li class="toc-l2"><a href="#empirical-grid">Empirical Mean V grid</a></li>
        <li class="toc-l2"><a href="#verification-grid">Verification Mean V grid</a></li>
        <li class="toc-l2"><a href="#suites">Per-suite scorecard</a></li>
      </ul>
    </div>
    <div id="wiki-topics-mount"></div>
  </aside>

  <main class="wiki-article wide">
    <div class="article-header">
      <h1>Mean V validation scorecard</h1>
    </div>
    <p class="site-sub">From Laminate Physics Wiki &middot; Verification &amp; Validation</p>

    <div class="article-body">
"##
    );
    out.push_str(&format!(
r#"      <aside class="infobox" aria-label="Scorecard summary">
        <div class="infobox-title">Validation Scorecard</div>
        <div class="infobox-sub">Auto-generated from <code>scorecard.json</code></div>
        <table><tbody>
          <tr><th scope="row">Empirical Mean V</th><td><strong>{overall_v_str}</strong></td></tr>
          <tr><th scope="row">Blind EFD Mean V</th><td><strong>{blind_v_str}</strong></td></tr>
          <tr><th scope="row">Gates met</th><td><strong>{emp_met} / {emp_tot}</strong></td></tr>
          <tr><th scope="row">Recorded suites</th><td>{suite_count} suites</td></tr>
          <tr><th scope="row">Methodology</th><td><a class="wikilink" href="mean-v.html" data-wiki-slug="mean-v">Mean V</a> &middot; <a class="wikilink" href="validation.html" data-wiki-slug="validation">V&amp;V</a></td></tr>
          <tr><th scope="row">Split policy</th><td><a class="wikilink" href="blind-validation.html" data-wiki-slug="blind-validation">Blind vs. Calibration</a></td></tr>
          <tr><th scope="row">Markdown ledger</th><td><a class="external" href="https://github.com/electricshipwrights/laminate-physics/blob/main/validation/SCORECARD.md" target="_blank" rel="noopener"><code>SCORECARD.md</code></a></td></tr>
        </tbody></table>
      </aside>

      <p>The <strong>Mean V validation scorecard</strong> tracks the continuous validation metric <code>V = 1 &minus; (1/n) &sum; tanh(|y<sub>i</sub> &minus; Y<sub>i</sub>| / s<sub>i</sub>) &isin; [0, 1]</code> (Oberkampf &amp; Trucano 2002, Eq. 16; see <a class="wikilink" href="mean-v.html" data-wiki-slug="mean-v">Mean V</a>) across every solver, validation split, and measurement level. This page is generated directly from <code>validation/scorecard.json</code> by <code>bazel run //crates/lam-scorecard:scorecard -- render</code>.</p>
      <p>Current empirical validation stands at <strong>Mean V = {overall_v_str}</strong> overall (held-out blind: <strong>{blind_v_str}</strong>; qualification gates met: <strong>{emp_met} / {emp_tot}</strong>). Quick scale: <code>1.00</code> exact &middot; <code>0.95</code> &approx; 5% error &middot; <code>0.90</code> &approx; 10% &middot; <code>0.85</code> &approx; 15% &middot; <code>0.78</code> &approx; 22%. Errors never cancel across signs.</p>
"#
    ));
    out.push_str(
r##"
      <h2 id="empirical-grid">Empirical validation Mean V grid (physical experiments only) <a class="anchor-link" href="#empirical-grid" aria-label="Link to section">#</a></h2>
      <p>Each cell shows <code>Mean V (n)</code> against physical towing-tank, water-tunnel, and wind-tunnel experiments, split into held-out <strong>Blind EFD</strong> (frozen parameters, never tuned) vs. <strong>Calibration / Dev</strong>, and by measurement specificity from global forces (<code>L<sub>1</sub></code>) down to local wake velocity fields (<code>L<sub>5</sub></code>); bound-only checks without a scalar reference (such as current <code>L<sub>3</sub></code> surface/wave checks) show <code>&mdash;</code> for <code>Mean V</code> while still counting in <strong>Gates met</strong>. See <a class="wikilink" href="blind-validation.html" data-wiki-slug="blind-validation">Blind vs. Calibration Split</a> for dataset provenance and <a class="wikilink" href="validation.html" data-wiki-slug="validation">Verification &amp; Validation</a> for methodology.</p>
      <div class="table-scroll">
        <table class="wikitable scorecard-table">
          <thead>
            <tr>
              <th>Solver</th>
              <th class="num">Overall Mean V (n)</th>
              <th class="num">Blind EFD</th>
              <th class="num">Calibration / Dev</th>
              <th class="num">L<sub>1</sub> Global</th>
              <th class="num">L<sub>2</sub> Comp.</th>
              <th class="num">L<sub>3</sub> Surf/Wave</th>
              <th class="num">L<sub>4</sub> Shear</th>
              <th class="num">L<sub>5</sub> Field</th>
              <th class="num">Gates met</th>
            </tr>
          </thead>
          <tbody>
"##
    );

    for &(solver, title) in SOLVER_ORDER {
        if solver == "multi" {
            continue;
        }
        let Some(tally_cell) = val["by_solver"].get(solver).filter(|v| !v.is_null()) else {
            continue;
        };
        let all_vals = emp_v_by_solver.get(solver).map(|v| v.as_slice()).unwrap_or(&[]);
        let sp_map = emp_v_by_solver_split.get(solver);
        let b_vals = sp_map
            .and_then(|m| m.get(SPLIT_BLIND))
            .map(|v| v.as_slice())
            .unwrap_or(&[]);
        let c_vals = sp_map
            .and_then(|m| m.get(SPLIT_CALIBRATION))
            .map(|v| v.as_slice())
            .unwrap_or(&[]);
        let m_map = emp_v_by_solver_meas.get(solver);

        out.push_str("          <tr>");
        out.push_str(&format!("<td>{}</td>", html_solver_title(title)));
        out.push_str(&fmt_html_v_cell(all_vals, true));
        out.push_str(&fmt_html_v_cell(b_vals, false));
        out.push_str(&fmt_html_v_cell(c_vals, false));
        for &ml in MEAS_LEVELS {
            let mv = m_map.and_then(|m| m.get(ml)).map(|v| v.as_slice()).unwrap_or(&[]);
            out.push_str(&fmt_html_v_cell(mv, false));
        }
        out.push_str(&fmt_html_tally_cell(Some(tally_cell), false));
        out.push_str("</tr>\n");
    }

    // Empirical totals row
    out.push_str("          <tr class=\"tot-row\"><td>All empirical validation</td>");
    out.push_str(&fmt_html_v_cell(&emp_v_all, true));
    out.push_str(&fmt_html_v_cell(
        emp_v_by_split.get(SPLIT_BLIND).map(|v| v.as_slice()).unwrap_or(&[]),
        true,
    ));
    out.push_str(&fmt_html_v_cell(
        emp_v_by_split.get(SPLIT_CALIBRATION).map(|v| v.as_slice()).unwrap_or(&[]),
        true,
    ));
    for &ml in MEAS_LEVELS {
        out.push_str(&fmt_html_v_cell(
            emp_v_by_meas.get(ml).map(|v| v.as_slice()).unwrap_or(&[]),
            true,
        ));
    }
    out.push_str(&fmt_html_tally_cell(Some(&val["total"]), true));
    out.push_str("</tr>\n");
    out.push_str(
r##"          </tbody>
        </table>
      </div>

      <h2 id="verification-grid">Verification Mean V &amp; gates grid (code &amp; 3-grid solution verification) <a class="anchor-link" href="#verification-grid" aria-label="Link to section">#</a></h2>
      <p>Checks against exact analytical solutions, spectral DNS, cross-code references (<a class="wikilink" href="hummingbird.html" data-wiki-slug="hummingbird">Hummingbird OpenFOAM v2512</a>, Capytaine, strip theory), and formal 3-grid Roache GCI convergence. Kept strictly separate from empirical towing-tank validation above.</p>
      <div class="table-scroll">
        <table class="wikitable scorecard-table">
          <thead>
            <tr>
              <th>Solver</th>
              <th class="num">Analytic / DNS Mean V (n)</th>
              <th class="num">Analytic Gates</th>
              <th class="num">Cross-Code Mean V (n)</th>
              <th class="num">Cross-Code Gates</th>
              <th class="num">3-Grid GCI Mean V (n)</th>
              <th class="num">GCI Gates</th>
            </tr>
          </thead>
          <tbody>
"##
    );

    for &(solver, title) in SOLVER_ORDER {
        if solver == "multi" {
            continue;
        }
        let Some(cells) = verif["by_solver"].get(solver).and_then(|v| v.as_object()) else {
            continue;
        };
        if cells.is_empty() {
            continue;
        }
        let vmap = ver_v_by_solver_bucket.get(solver);
        out.push_str("          <tr>");
        out.push_str(&format!("<td>{}</td>", html_solver_title(title)));
        for &bk in VERIF_BUCKETS {
            let vals = vmap.and_then(|m| m.get(bk)).map(|v| v.as_slice()).unwrap_or(&[]);
            out.push_str(&fmt_html_v_cell(vals, false));
            out.push_str(&fmt_html_tally_cell(cells.get(bk), false));
        }
        out.push_str("</tr>\n");
    }

    let vt = &verif["totals"];
    out.push_str("          <tr class=\"tot-row\"><td>All verification</td>");
    for &bk in VERIF_BUCKETS {
        let vals = ver_v_by_bucket.get(bk).map(|v| v.as_slice()).unwrap_or(&[]);
        out.push_str(&fmt_html_v_cell(vals, true));
        out.push_str(&fmt_html_tally_cell(vt.get(bk), true));
    }
    out.push_str("</tr>\n");
    out.push_str(
r##"          </tbody>
        </table>
      </div>

      <h2 id="suites">Per-suite scorecard <a class="anchor-link" href="#suites" aria-label="Link to section">#</a></h2>
      <p>Every registered validation runner in <code>crates/lam-scorecard</code>. Click a suite name for the full check-by-check table in <a class="external" href="https://github.com/electricshipwrights/laminate-physics/blob/main/validation/SCORECARD.md" target="_blank" rel="noopener"><code>validation/SCORECARD.md</code></a>.</p>
      <div class="table-scroll">
        <table class="wikitable scorecard-table">
          <thead>
            <tr>
              <th>Suite</th>
              <th>V&amp;V</th>
              <th>Split</th>
              <th>Run</th>
              <th class="num">Gates met</th>
              <th class="num">Mean V (n)</th>
              <th class="num">Wall time</th>
              <th>Measured at</th>
            </tr>
          </thead>
          <tbody>
"##
    );

    for s in suites {
        let sid = s["id"].as_str().unwrap_or("");
        let run = &s["run"];
        let svv = s.get("vv").and_then(|v| v.as_str()).unwrap_or(VV_CODE);
        let ssplit = s.get("val_split").and_then(|v| v.as_str()).unwrap_or("");
        let split_label = if svv == VV_VALIDATION && !ssplit.is_empty() {
            val_split_short(ssplit)
        } else {
            "—"
        };
        let rstat = run.get("status").and_then(|v| v.as_str()).unwrap_or("");
        let (r_cls, r_txt) = match rstat {
            "ok" => ("st-ok", "ran"),
            "failed" => ("st-bad", "failed"),
            "timeout" => ("st-bad", "timed out"),
            "skipped" => ("st-mut", "skipped"),
            _ => ("st-mut", "not run"),
        };
        let checks = s["checks"].as_array().map(|a| a.as_slice()).unwrap_or(&[]);
        let scored: Vec<&Value> = checks
            .iter()
            .filter(|c| c.get("status").and_then(|v| v.as_str()) != Some("info"))
            .collect();
        let met = scored
            .iter()
            .filter(|c| c.get("status").and_then(|v| v.as_str()) == Some("met"))
            .count();
        let gates_html = if scored.is_empty() {
            r#"<td class="num v-empty">&mdash;</td>"#.to_string()
        } else {
            format!(r#"<td class="num">{met} / {}</td>"#, scored.len())
        };
        let vm_d = s.get("validation_metrics");
        let (vm_mean, vm_n) = if svv == VV_VALIDATION {
            let m = vm_d.and_then(|m| m.get("v_emp_mean").and_then(|v| v.as_f64()));
            let n = vm_d.and_then(|m| m.get("n_emp_v").and_then(|v| v.as_u64()));
            match (m, n) {
                (Some(mv), Some(nv)) => (Some(mv), nv),
                _ => (
                    vm_d.and_then(|m| m.get("v_mean").and_then(|v| v.as_f64())),
                    vm_d.and_then(|m| m.get("n_v").and_then(|v| v.as_u64())).unwrap_or(0),
                ),
            }
        } else {
            (
                vm_d.and_then(|m| m.get("v_mean").and_then(|v| v.as_f64())),
                vm_d.and_then(|m| m.get("n_v").and_then(|v| v.as_u64())).unwrap_or(0),
            )
        };
        let v_html = match vm_mean {
            Some(m) if vm_n > 0 => {
                let cls = if m >= 0.90 { "v-hi" } else if m >= 0.80 { "v-mid" } else { "v-lo" };
                format!(r#"<td class="num {cls}">{m:.3} <span class="vn">({vm_n})</span></td>"#)
            }
            Some(m) => {
                let cls = if m >= 0.90 { "v-hi" } else if m >= 0.80 { "v-mid" } else { "v-lo" };
                format!(r#"<td class="num {cls}">{m:.3}</td>"#)
            }
            None => r#"<td class="num v-empty">&mdash;</td>"#.to_string(),
        };
        let wall = match run.get("wall_s").and_then(|v| v.as_f64()) {
            Some(w) => format!("{w:.0} s"),
            None => "&mdash;".to_string(),
        };
        let when = match run.get("git_sha").and_then(|v| v.as_str()).filter(|x| !x.is_empty()) {
            Some(sha) => {
                let date = run.get("started_utc").and_then(|v| v.as_str()).unwrap_or("");
                let d10 = date.get(..10).unwrap_or(date);
                let s7 = sha.get(..7).unwrap_or(sha);
                let plus = if run.get("sources_dirty").and_then(|v| v.as_bool()).unwrap_or(false) {
                    "+"
                } else {
                    ""
                };
                format!("{d10} <code>{s7}</code>{plus}")
            }
            None => "&mdash;".to_string(),
        };
        let esc_id = html_escape(sid);
        out.push_str(&format!(
            "          <tr><td><a href=\"https://github.com/electricshipwrights/laminate-physics/blob/main/validation/SCORECARD.md#{esc_id}\"><code>{esc_id}</code></a></td><td>{}</td><td>{}</td><td class=\"{r_cls}\">{r_txt}</td>{gates_html}{v_html}<td class=\"num\">{wall}</td><td>{when}</td></tr>\n",
            html_escape(vv_short(svv)),
            html_escape(split_label),
        ));
    }

    out.push_str(
r#"          </tbody>
        </table>
      </div>
    </div>

    <div id="wiki-navbox-mount"></div>

    <div class="catlinks">
      <strong>Category:</strong> Verification &amp; Validation &middot;
      <strong>Data source:</strong> <a class="external" href="https://github.com/electricshipwrights/laminate-physics/blob/main/validation/scorecard.json" target="_blank" rel="noopener"><code>validation/scorecard.json</code></a>
    </div>
    <footer class="wiki-footer">
      Auto-generated from <code>validation/scorecard.json</code> via <code>bazel run //crates/lam-scorecard:scorecard -- render</code>.
    </footer>
  </main>
</div>

<script src="wiki.js"></script>
</body>
</html>
"#
    );
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Registry audit, stale, diff, list, files, check
// ---------------------------------------------------------------------------------------------

pub fn registry_problems(cfg: &Config) -> Vec<String> {
    let mut problems = Vec::new();
    let registered: BTreeSet<String> = cfg
        .suites
        .iter()
        .filter_map(|s| s.script.map(str::to_string))
        .collect();
    let excluded: BTreeSet<String> = cfg.excluded.iter().map(|(k, _)| k.clone()).collect();

    let mut on_disk = BTreeSet::new();
    if let Ok(entries) = fs::read_dir(cfg.abs("scripts")) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_file()
                && let Some(name) = p.file_name().and_then(|s| s.to_str())
                && name.ends_with(".py")
                && (name.starts_with("validate_") || name.starts_with("run_"))
            {
                on_disk.insert(name.to_string());
            }
        }
    }

    for script in on_disk.difference(&registered.union(&excluded).cloned().collect()) {
        problems.push(format!(
            "scripts/{script} is neither a suite in lam_scorecard::suites::SUITES nor listed in EXCLUDED"
        ));
    }
    for script in registered.union(&excluded) {
        if !cfg.abs(&format!("scripts/{script}")).is_file() {
            problems.push(format!(
                "lam_scorecard::suites names scripts/{script}, which does not exist"
            ));
        }
    }

    let mut id_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for s in &cfg.suites {
        *id_counts.entry(s.id).or_insert(0) += 1;
    }
    for (dup, n) in id_counts {
        if n > 1 {
            problems.push(format!("duplicate suite id {dup}"));
        }
    }

    for s in &cfg.suites {
        if s.script.is_none() && s.rust_suite.is_none() {
            problems.push(format!("suite {} has neither script nor rust_suite", s.id));
        }
        if solver_sources(s.solver).is_none() || solver_title(s.solver).is_none() {
            problems.push(format!("suite {} has unknown solver group {}", s.id, s.solver));
        }
        if !VV_KINDS.contains(&s.vv) {
            problems.push(format!("suite {} has unknown vv category {}", s.id, s.vv));
        }
        if s.vv == VV_VALIDATION {
            if !VAL_TIERS.contains(&s.val_tier) {
                problems.push(format!("empirical validation suite {} must declare val_tier in {VAL_TIERS:?}", s.id));
            }
            if !VAL_SPLITS.contains(&s.val_split) {
                problems.push(format!("empirical validation suite {} must declare val_split in {VAL_SPLITS:?}", s.id));
            }
            if !MEAS_LEVELS.contains(&s.measurement_level) {
                problems.push(format!("empirical validation suite {} must declare measurement_level in {MEAS_LEVELS:?}", s.id));
            }
            if s.applications.is_empty() {
                problems.push(format!("empirical validation suite {} must declare at least one application pyramid in applications", s.id));
            }
        } else {
            if !s.val_tier.is_empty() && !VAL_TIERS.contains(&s.val_tier) {
                problems.push(format!("suite {} has unknown val_tier {}", s.id, s.val_tier));
            }
            if !s.val_split.is_empty() && !VAL_SPLITS.contains(&s.val_split) {
                problems.push(format!("suite {} has unknown val_split {}", s.id, s.val_split));
            }
            if !s.measurement_level.is_empty() && !MEAS_LEVELS.contains(&s.measurement_level) {
                problems.push(format!("suite {} has unknown measurement_level {}", s.id, s.measurement_level));
            }
        }
        for &app in s.applications {
            if !APP_PYRAMIDS.contains(&app) {
                problems.push(format!("suite {} has unknown application pyramid {app}", s.id));
            }
        }
        if !ROLE_KINDS.contains(&s.test_role()) {
            problems.push(format!("suite {} has unknown test_role {}", s.id, s.test_role()));
        }
        if s.extract.is_some() && s.raw_path().is_empty() {
            problems.push(format!("suite {} has an extractor but no result file", s.id));
        }
    }

    // Calibration manifest & literature E1 audit
    let mut lit_files = Vec::new();
    if let Ok(entries) = fs::read_dir(cfg.abs("validation/literature")) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_file()
                && let Some(name) = p.file_name().and_then(|s| s.to_str())
                && name.ends_with(".json")
            {
                lit_files.push(name.to_string());
            }
        }
    }
    lit_files.sort();
    if !lit_files.is_empty() {
        let manifest_path = cfg.abs(CALIBRATION_MANIFEST);
        if !manifest_path.is_file() {
            problems.push(format!(
                "{CALIBRATION_MANIFEST} is missing (required to classify {} validation/literature/*.json datasets)",
                lit_files.len()
            ));
        } else {
            match cfg.load_json(CALIBRATION_MANIFEST) {
                Err(e) => problems.push(format!("{CALIBRATION_MANIFEST} could not be parsed: {e}")),
                Ok(manifest) => {
                    if let Some(mobj) = manifest.as_object() {
                        let valid_splits = [SPLIT_BLIND, SPLIT_CALIBRATION, "verification_or_forcing"];
                        let mut listed: BTreeMap<String, String> = BTreeMap::new();
                        match mobj.get("datasets").and_then(|v| v.as_array()) {
                            None => problems.push(format!("{CALIBRATION_MANIFEST} must contain a `datasets` list")),
                            Some(entries) => {
                                for (idx, e) in entries.iter().enumerate() {
                                    let Some(eo) = e.as_object() else {
                                        problems.push(format!("{CALIBRATION_MANIFEST} datasets[{idx}] must be an object"));
                                        continue;
                                    };
                                    let Some(fname) = eo.get("file").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) else {
                                        problems.push(format!("{CALIBRATION_MANIFEST} datasets[{idx}] missing non-empty string `file`"));
                                        continue;
                                    };
                                    if listed.contains_key(fname) {
                                        problems.push(format!("{CALIBRATION_MANIFEST} has duplicate dataset entry `{fname}`"));
                                        continue;
                                    }
                                    let split = eo.get("split").and_then(|v| v.as_str());
                                    if split.is_none_or(|sp| !valid_splits.contains(&sp)) {
                                        let repr = match eo.get("split") {
                                            Some(Value::String(s)) => format!("'{s}'"),
                                            other => format!("{other:?}"),
                                        };
                                        problems.push(format!("{CALIBRATION_MANIFEST} dataset `{fname}` has invalid split {repr}"));
                                    }
                                    if eo.get("solvers").and_then(|v| v.as_array()).is_none_or(|a| a.is_empty()) {
                                        problems.push(format!("{CALIBRATION_MANIFEST} dataset `{fname}` missing non-empty `solvers` list"));
                                    }
                                    if eo.get("rationale").and_then(|v| v.as_str()).is_none_or(|s| s.trim().is_empty()) {
                                        problems.push(format!("{CALIBRATION_MANIFEST} dataset `{fname}` missing non-empty `rationale`"));
                                    }
                                    listed.insert(fname.to_string(), split.unwrap_or("").to_string());
                                }
                            }
                        }
                        let lit_set: BTreeSet<String> = lit_files.iter().cloned().collect();
                        let listed_set: BTreeSet<String> = listed.keys().cloned().collect();
                        for f in lit_set.difference(&listed_set) {
                            problems.push(format!("validation/literature/{f} is missing from {CALIBRATION_MANIFEST}"));
                        }
                        for f in listed_set.difference(&lit_set) {
                            problems.push(format!("{CALIBRATION_MANIFEST} lists nonexistent dataset validation/literature/{f}"));
                        }
                        if let Some(ledger) = mobj.get("model_parameter_ledger").and_then(|v| v.as_array()) {
                            for (idx, item) in ledger.iter().enumerate() {
                                let Some(io) = item.as_object() else {
                                    problems.push(format!("{CALIBRATION_MANIFEST} model_parameter_ledger[{idx}] must be an object"));
                                    continue;
                                };
                                let lid_fallback = format!("index_{idx}");
                                let lid = io.get("id").and_then(|v| v.as_str()).unwrap_or(&lid_fallback);
                                if let Some(files) = io.get("files").and_then(|v| v.as_array()) {
                                    for rf in files {
                                        let ok = rf.as_str().is_some_and(|p| cfg.abs(p).is_file());
                                        if !ok {
                                            let s = rf.as_str().unwrap_or("");
                                            problems.push(format!("{CALIBRATION_MANIFEST} ledger `{lid}` references missing file `{s}`"));
                                        }
                                    }
                                }
                                if let Some(ds_arr) = io.get("informed_by_datasets").and_then(|v| v.as_array()) {
                                    for dsv in ds_arr {
                                        let ds = dsv.as_str().unwrap_or("");
                                        match listed.get(ds) {
                                            None => problems.push(format!(
                                                "{CALIBRATION_MANIFEST} ledger `{lid}` informed_by_datasets references unknown dataset `{ds}`"
                                            )),
                                            Some(sp) if sp == SPLIT_BLIND => problems.push(format!(
                                                "{CALIBRATION_MANIFEST} ledger `{lid}` lists `{ds}` in informed_by_datasets, which is classified as `{SPLIT_BLIND}` (must be reclassified to `{SPLIT_CALIBRATION}`)"
                                            )),
                                            _ => {}
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        problems.push(format!("{CALIBRATION_MANIFEST} root must be a JSON object"));
                    }
                }
            }
        }
        for fname in &lit_files {
            let rel_lit = format!("validation/literature/{fname}");
            match cfg.load_json(&rel_lit) {
                Err(e) => problems.push(format!("{rel_lit} could not be parsed: {e}")),
                Ok(lit_obj) => {
                    if lit_obj.is_object() && lit_obj.get("experimental_uncertainty").is_some() {
                        problems.extend(validate_e1_block(&lit_obj, &rel_lit));
                    }
                }
            }
        }
    }
    problems
}

fn recorded_runner(meta: &Value) -> &'static str {
    if meta.get("runner").and_then(|v| v.as_str()) == Some("rust")
        || meta
            .get("command")
            .and_then(|v| v.as_str())
            .is_some_and(|c| c.starts_with("lamx "))
    {
        "rust"
    } else {
        "python"
    }
}

pub fn stale_suites(cfg: &Config) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    for suite in &cfg.suites {
        let run_path = format!("{RUNS_DIR}/{}.json", suite.id);
        if !cfg.abs(&run_path).is_file() {
            out.push((suite.id.to_string(), "never run".to_string()));
            continue;
        }
        let meta = cfg.load_json(&run_path)?;
        if meta.get("status").and_then(|v| v.as_str()) == Some("skipped") {
            let why = meta.get("skip_reason").and_then(|v| v.as_str()).unwrap_or("");
            out.push((suite.id.to_string(), format!("skipped ({why})")));
            continue;
        }
        let rec_runner = recorded_runner(&meta);
        let cur_digest = sources_digest(cfg, suite, rec_runner)?;
        if meta.get("sources_digest").and_then(|v| v.as_str()) == Some(cur_digest.as_str()) {
            continue;
        }
        let sha = meta.get("git_sha").and_then(|v| v.as_str()).unwrap_or("");
        let files = source_files(&cfg.root, suite, rec_runner);
        let changed: Vec<String> = if !sha.is_empty() && !files.is_empty() {
            let mut args = vec!["diff", "--name-only", sha, "--"];
            let refs: Vec<&str> = files.iter().map(|s| s.as_str()).collect();
            args.extend(refs);
            git_stdout(&cfg.root, &args)
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(str::to_string)
                .collect()
        } else {
            Vec::new()
        };
        if !changed.is_empty() {
            let shown = if changed.len() > 3 {
                format!("{} and {} more", changed[..3].join(", "), changed.len() - 3)
            } else {
                changed.join(", ")
            };
            let s7 = sha.get(..7).unwrap_or(sha);
            out.push((
                suite.id.to_string(),
                format!("sources changed since it was measured at {s7}: {shown}"),
            ));
        } else {
            let date = meta.get("started_utc").and_then(|v| v.as_str()).unwrap_or("");
            let d10 = date.get(..10).unwrap_or(date);
            out.push((
                suite.id.to_string(),
                format!("sources changed since it was measured ({d10})"),
            ));
        }
    }
    Ok(out)
}

/// Structural JSON equality where integer `0` and float `0.0` (e.g. `1` vs `1.0`) compare equal
/// just like Python's `1 == 1.0`.
pub fn json_eq_py(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Number(x), Value::Number(y)) => {
            if let (Some(xi), Some(yi)) = (x.as_i64(), y.as_i64()) {
                xi == yi
            } else if let (Some(xf), Some(yf)) = (x.as_f64(), y.as_f64()) {
                xf == yf
            } else {
                x == y
            }
        }
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Array(xs), Value::Array(ys)) => {
            xs.len() == ys.len() && xs.iter().zip(ys.iter()).all(|(x, y)| json_eq_py(x, y))
        }
        (Value::Object(xm), Value::Object(ym)) => {
            xm.len() == ym.len()
                && xm
                    .iter()
                    .all(|(k, xv)| ym.get(k).is_some_and(|yv| json_eq_py(xv, yv)))
        }
        _ => false,
    }
}

pub fn cmd_score(cfg: &Config) -> i32 {
    let card = match build_scorecard(cfg) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("ERROR: {e}");
            return 2;
        }
    };
    if let Err(e) = cfg.dump_json(SCORECARD_JSON, &card) {
        eprintln!("ERROR: {e}");
        return 2;
    }
    let tv = &card["summary"]["targets_by_vv"];
    let parts: Vec<String> = VV_KINDS
        .iter()
        .map(|&v| format!("{} {}/{}", vv_label(v), tv[v]["met"], tv[v]["total"]))
        .collect();
    println!("targets met: {}", parts.join(", "));
    let st_parts: Vec<String> = ["ok", "failed", "timeout", "skipped", "not_run"]
        .iter()
        .filter_map(|&st| {
            let n = card["summary"]["suites"][st].as_u64().unwrap_or(0);
            if n > 0 { Some(format!("{n} {st}")) } else { None }
        })
        .collect();
    println!("suites: {}", st_parts.join(", "));
    let mut errors = 0usize;
    if let Some(suites) = card["suites"].as_array() {
        for s in suites {
            if let Some(err) = s.get("extract_error").and_then(|v| v.as_str()) {
                eprintln!("  extract error in {}: {err}", s["id"].as_str().unwrap_or(""));
                errors += 1;
            }
        }
    }
    println!("wrote {SCORECARD_JSON}");
    if errors > 0 { 2 } else { 0 }
}

pub fn cmd_render(cfg: &Config) -> i32 {
    let card = match cfg.load_json(SCORECARD_JSON) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("ERROR: {e}");
            return 2;
        }
    };
    let text = match render(&card) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("ERROR: {e}");
            return 2;
        }
    };
    if let Err(e) = cfg.write_text_atomic(SCORECARD_MD, &text) {
        eprintln!("ERROR: {e}");
        return 2;
    }
    println!("wrote {SCORECARD_MD}");
    let html = match render_html(&card) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("ERROR: {e}");
            return 2;
        }
    };
    if let Err(e) = cfg.write_text_atomic(SCORECARD_HTML, &html) {
        eprintln!("ERROR: {e}");
        return 2;
    }
    println!("wrote {SCORECARD_HTML}");
    0
}

pub fn cmd_check(cfg: &Config) -> i32 {
    let mut problems = registry_problems(cfg);
    if cfg.abs(SCORECARD_JSON).is_file() {
        match (cfg.load_json(SCORECARD_JSON), build_scorecard(cfg)) {
            (Ok(recorded), Ok(fresh)) => {
                if !json_eq_py(&recorded, &fresh) {
                    problems.push(format!(
                        "{SCORECARD_JSON} does not match the recorded results; run `bazel run //crates/lam-scorecard:scorecard -- score` and `render`"
                    ));
                }
                let md = fs::read_to_string(cfg.abs(SCORECARD_MD)).unwrap_or_default();
                match render(&recorded) {
                    Ok(expected_md) => {
                        if md != expected_md {
                            problems.push(format!(
                                "{SCORECARD_MD} does not match {SCORECARD_JSON}; run `bazel run //crates/lam-scorecard:scorecard -- render`"
                            ));
                        }
                    }
                    Err(e) => problems.push(e),
                }
                let html = fs::read_to_string(cfg.abs(SCORECARD_HTML)).unwrap_or_default();
                match render_html(&recorded) {
                    Ok(expected_html) => {
                        if html != expected_html {
                            problems.push(format!(
                                "{SCORECARD_HTML} does not match {SCORECARD_JSON}; run `bazel run //crates/lam-scorecard:scorecard -- render`"
                            ));
                        }
                    }
                    Err(e) => problems.push(e),
                }
                if let Some(suites) = fresh["suites"].as_array() {
                    for s in suites {
                        if let Some(err) = s.get("extract_error").and_then(|v| v.as_str()) {
                            problems.push(format!("suite {}: {err}", s["id"].as_str().unwrap_or("")));
                        }
                    }
                }
            }
            (Err(e), _) | (_, Err(e)) => problems.push(e),
        }
    } else {
        problems.push(format!(
            "{SCORECARD_JSON} is missing; run `bazel run //crates/lam-scorecard:scorecard -- score` and `render`"
        ));
    }
    for p in &problems {
        eprintln!("ERROR: {p}");
    }
    if problems.is_empty() {
        println!(
            "scorecard OK: {} suites registered, {} runners excluded, {SCORECARD_JSON}, {SCORECARD_MD}, and {SCORECARD_HTML} in sync.",
            cfg.suites.len(),
            cfg.excluded.len()
        );
        0
    } else {
        1
    }
}

pub fn cmd_stale(cfg: &Config, strict: bool, ids: bool) -> i32 {
    let stale = match stale_suites(cfg) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("ERROR: {e}");
            return 2;
        }
    };
    for (sid, why) in &stale {
        println!("{sid}: {why}");
    }
    if stale.is_empty() {
        println!("every suite was measured on the current solver sources");
    }
    if ids {
        let joined: Vec<&str> = stale.iter().map(|(s, _)| s.as_str()).collect();
        println!("{}", joined.join(","));
    }
    if !stale.is_empty() && strict { 1 } else { 0 }
}

pub fn format_diff(
    old: &Value,
    new: &Value,
    min_move: f64,
    min_v_move: f64,
    flips_only: bool,
) -> Result<String, String> {
    let old_suites = old["suites"].as_array().ok_or("missing old suites")?;
    let new_suites = new["suites"].as_array().ok_or("missing new suites")?;
    let mut old_checks: BTreeMap<String, &Value> = BTreeMap::new();
    for s in old_suites {
        let sid = s["id"].as_str().unwrap_or("");
        for c in s["checks"].as_array().map(|a| a.as_slice()).unwrap_or(&[]) {
            let cid = c["id"].as_str().unwrap_or("");
            old_checks.insert(format!("{sid}/{cid}"), c);
        }
    }
    let mut new_checks: Vec<(String, &Value)> = Vec::new();
    let mut new_keys: BTreeSet<String> = BTreeSet::new();
    for s in new_suites {
        let sid = s["id"].as_str().unwrap_or("");
        for c in s["checks"].as_array().map(|a| a.as_slice()).unwrap_or(&[]) {
            let key = format!("{sid}/{}", c["id"].as_str().unwrap_or(""));
            new_keys.insert(key.clone());
            new_checks.push((key, c));
        }
    }
    let old_keys: BTreeSet<String> = old_checks.keys().cloned().collect();
    let added = new_keys.difference(&old_keys).count();
    let removed = old_keys.difference(&new_keys).count();

    let mut flips = Vec::new();
    let mut moves = Vec::new();
    let mut v_moves = Vec::new();
    for (cid, c) in &new_checks {
        let Some(&o) = old_checks.get(cid) else {
            continue;
        };
        if o["status"] != c["status"] {
            flips.push((cid.as_str(), o, *c));
        }
        let a = o.get("error").or_else(|| o.get("measured")).and_then(|v| v.as_f64());
        let b = c.get("error").or_else(|| c.get("measured")).and_then(|v| v.as_f64());
        if let (Some(av), Some(bv)) = (a, b)
            && (bv - av).abs() > min_move * av.abs().max(bv.abs()).max(1e-12)
        {
            moves.push((cid.as_str(), av, bv, *c));
        }
        let vo = o.get("v_metric").and_then(|v| v.as_f64()).or_else(|| check_validation_metric(o));
        let vn = c.get("v_metric").and_then(|v| v.as_f64()).or_else(|| check_validation_metric(c));
        if let (Some(vov), Some(vnv)) = (vo, vn)
            && (vnv - vov).abs() >= min_v_move
        {
            v_moves.push((cid.as_str(), vov, vnv));
        }
    }

    let mut out = Vec::new();
    out.push(format!(
        "checks: {} -> {}; added {added}, removed {removed}",
        old_checks.len(),
        new_checks.len()
    ));
    for (cid, o, c) in flips {
        let os = o["status"].as_str().unwrap_or("");
        let cs = c["status"].as_str().unwrap_or("");
        let o_str = {
            let e = fmt_err(o);
            if !e.is_empty() { e } else { fmt_num(o.get("measured").and_then(|v| v.as_f64())) }
        };
        let c_str = {
            let e = fmt_err(c);
            if !e.is_empty() { e } else { fmt_num(c.get("measured").and_then(|v| v.as_f64())) }
        };
        out.push(format!("  {os:>4} -> {cs:<4} {cid}  ({o_str} -> {c_str})"));
    }
    if !flips_only {
        moves.sort_by(|x, y| (-(x.2 - x.1).abs()).total_cmp(&(-(y.2 - y.1).abs())));
        for (cid, a, b, c) in moves {
            if c.get("kind").and_then(|v| v.as_str()) == Some("rel") && c.get("error").is_some() {
                out.push(format!("  moved {cid}: {:+.1}% -> {:+.1}%", 100.0 * a, 100.0 * b));
            } else {
                out.push(format!("  moved {cid}: {} -> {}", fmt_num(Some(a)), fmt_num(Some(b))));
            }
        }
        v_moves.sort_by(|x, y| (-(x.2 - x.1).abs()).total_cmp(&(-(y.2 - y.1).abs())));
        for (cid, vo, vn) in v_moves {
            out.push(format!("  moved V {cid}: {vo:.3} -> {vn:.3} ({:+.3})", vn - vo));
        }
    }
    let mut sids: Vec<&str> = new_suites
        .iter()
        .filter_map(|s| s.get("id").and_then(|v| v.as_str()))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    sids.sort();
    for sid in sids {
        let o = old_suites.iter().find(|s| s.get("id").and_then(|v| v.as_str()) == Some(sid));
        let n = new_suites.iter().find(|s| s.get("id").and_then(|v| v.as_str()) == Some(sid));
        if let (Some(o), Some(n)) = (o, n) {
            let ost = o["run"]["status"].as_str().unwrap_or("");
            let nst = n["run"]["status"].as_str().unwrap_or("");
            if ost != nst {
                out.push(format!("  suite {sid}: {ost} -> {nst}"));
            }
            if !flips_only {
                let om = o
                    .get("validation_metrics")
                    .cloned()
                    .unwrap_or_else(|| suite_validation_summary(o["checks"].as_array().map(|a| a.as_slice()).unwrap_or(&[])));
                let nm = n
                    .get("validation_metrics")
                    .cloned()
                    .unwrap_or_else(|| suite_validation_summary(n["checks"].as_array().map(|a| a.as_slice()).unwrap_or(&[])));
                let is_emp = n.get("vv").and_then(|v| v.as_str()) == Some(VV_VALIDATION);
                let vo_s = if is_emp {
                    om.get("v_emp_mean").and_then(|v| v.as_f64()).or_else(|| om.get("v_mean").and_then(|v| v.as_f64()))
                } else {
                    om.get("v_mean").and_then(|v| v.as_f64())
                };
                let vn_s = if is_emp {
                    nm.get("v_emp_mean").and_then(|v| v.as_f64()).or_else(|| nm.get("v_mean").and_then(|v| v.as_f64()))
                } else {
                    nm.get("v_mean").and_then(|v| v.as_f64())
                };
                if let (Some(vov), Some(vnv)) = (vo_s, vn_s)
                    && (vnv - vov).abs() >= min_v_move
                {
                    out.push(format!("  suite {sid} V: {vov:.3} -> {vnv:.3} ({:+.3})", vnv - vov));
                }
            }
        }
    }
    Ok(out.join("\n") + "\n")
}

pub fn cmd_diff(
    cfg: &Config,
    old_path: &str,
    new_path: Option<&str>,
    min_move: f64,
    min_v_move: f64,
    flips_only: bool,
) -> i32 {
    let read_file = |p: &str| -> Result<Value, String> {
        let resolved = crate::resolve_user_path(Path::new(p));
        let txt = fs::read_to_string(&resolved)
            .map_err(|e| format!("read {}: {e}", resolved.display()))?;
        serde_json::from_str(&txt).map_err(|e| format!("parse {}: {e}", resolved.display()))
    };
    let old = match read_file(old_path) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("ERROR: {e}");
            return 2;
        }
    };
    let new = match new_path {
        Some(p) if !p.is_empty() => match read_file(p) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("ERROR: {e}");
                return 2;
            }
        },
        _ => match cfg.load_json(SCORECARD_JSON) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("ERROR: {e}");
                return 2;
            }
        },
    };
    match format_diff(&old, &new, min_move, min_v_move, flips_only) {
        Ok(s) => {
            print!("{s}");
            0
        }
        Err(e) => {
            eprintln!("ERROR: {e}");
            2
        }
    }
}

pub fn format_list(cfg: &Config, vv_filter: &str, role_filter: &str) -> String {
    let shown: Vec<&Suite> = cfg
        .suites
        .iter()
        .filter(|s| {
            (vv_filter.is_empty() || s.vv == vv_filter)
                && (role_filter.is_empty() || s.test_role() == role_filter)
        })
        .collect();
    let mut out = Vec::new();
    for s in &shown {
        let mut needs = Vec::new();
        if s.no_metal_args.is_none() {
            needs.push("Metal".to_string());
        }
        if !s.bricks.is_empty() {
            needs.push(format!("bricks: {}", s.bricks.join(", ")));
        }
        if let Some(rs) = s.rust_suite {
            needs.push(format!("lamx validate {rs}"));
        }
        let scored = if s.extract.is_some() { "scored" } else { "status only" };
        let vtier = val_tier_short(s.val_tier);
        let vsplit = val_split_short(s.val_split);
        let needs_s = if needs.is_empty() {
            String::new()
        } else {
            format!("   [{}]", needs.join("; "))
        };
        out.push(format!(
            "{:24} {:16} {:11} {:10} {:10} {:5} {:12} {} {}{needs_s}",
            s.id,
            vv_short(s.vv),
            role_short(s.test_role()),
            vtier,
            vsplit,
            s.tier,
            scored,
            s.runner_label(),
            s.args.join(" "),
        ));
    }
    out.push(format!(
        "\n{}/{} suites shown; {} runners excluded:",
        shown.len(),
        cfg.suites.len(),
        cfg.excluded.len()
    ));
    for (script, why) in &cfg.excluded {
        out.push(format!("  scripts/{script}: {why}"));
    }
    out.join("\n") + "\n"
}

pub fn scorecard_files(cfg: &Config) -> Vec<String> {
    let mut fixed: Vec<String> = cfg
        .suites
        .iter()
        .filter(|s| !s.result_path.is_empty() && cfg.abs(s.result_path).is_file())
        .map(|s| s.result_path.to_string())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut out = vec![
        SCORECARD_JSON.to_string(),
        SCORECARD_MD.to_string(),
        SCORECARD_HTML.to_string(),
        RUNS_DIR.to_string(),
        RAW_DIR.to_string(),
    ];
    out.append(&mut fixed);
    out
}

pub fn cmd_rescan(cfg: &Config) -> i32 {
    for suite in &cfg.suites {
        let run_path = format!("{RUNS_DIR}/{}.json", suite.id);
        let log_path = cfg.abs(&format!("{LOGS_DIR}/{}.log", suite.id));
        if !(cfg.abs(&run_path).is_file() && log_path.is_file()) {
            continue;
        }
        let Ok(mut meta) = cfg.load_json(&run_path) else {
            continue;
        };
        if meta.get("status_lines").is_none() {
            continue;
        }
        let log_mtime = fs::metadata(&log_path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|mt| mt.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs_f64());
        let started = meta
            .get("started_utc")
            .and_then(|v| v.as_str())
            .and_then(parse_utc_iso);
        let wall = meta.get("wall_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let from_run = match (log_mtime, started) {
            (Some(mt), Some(st)) => (mt - (st + wall)).abs() <= 60.0,
            _ => false,
        };
        if !from_run {
            println!("{}: kept log is not from the recorded run; left as recorded", suite.id);
            continue;
        }
        let bytes = fs::read(&log_path).unwrap_or_default();
        let text = String::from_utf8_lossy(&bytes);
        let new_lines = Value::Array(parse_status_lines(&text));
        let mut changed = meta.get("status_lines") != Some(&new_lines);
        let old_len = meta["status_lines"].as_array().map(|a| a.len()).unwrap_or(0);
        let new_len = new_lines.as_array().map(|a| a.len()).unwrap_or(0);
        let mut tail_refreshed = false;
        if let Some(obj) = meta.as_object_mut() {
            obj.insert("status_lines".to_string(), new_lines);
            if obj.get("status").and_then(|v| v.as_str()) != Some("ok") {
                let new_tail = json!(failure_tail(&cfg.root, &text));
                if obj.get("log_tail") != Some(&new_tail) {
                    changed = true;
                    tail_refreshed = true;
                }
                obj.insert("log_tail".to_string(), new_tail);
            }
        }
        if changed {
            println!(
                "{}: {old_len} -> {new_len} verdict lines{}",
                suite.id,
                if tail_refreshed { "; closing lines refreshed" } else { "" }
            );
            let _ = cfg.dump_json(&run_path, &meta);
        }
    }
    0
}

pub struct RunOpts {
    pub only: String,
    pub tier: String,
    pub stale_only: bool,
    pub fail_fast: bool,
    pub runner: String,
}

pub fn select_suites(cfg: &Config, only: &str, tier: &str, stale_only: bool) -> Result<Vec<Suite>, String> {
    let mut suites = cfg.suites.clone();
    if stale_only {
        let stale: HashSet<String> = stale_suites(cfg)?.into_iter().map(|(id, _)| id).collect();
        suites.retain(|s| stale.contains(s.id));
    }
    if !only.is_empty() {
        let wanted: Vec<&str> = only.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
        let known: HashMap<&str, Suite> = cfg.suites.iter().map(|s| (s.id, *s)).collect();
        let unknown: Vec<&str> = wanted.iter().copied().filter(|w| !known.contains_key(w)).collect();
        if !unknown.is_empty() {
            return Err(format!(
                "unknown suite(s): {}; see `scorecard list`",
                unknown.join(", ")
            ));
        }
        suites = wanted.into_iter().map(|w| known[w]).collect();
    }
    if tier == "fast" {
        suites.retain(|s| s.tier == "fast");
    }
    Ok(suites)
}

pub fn cmd_run(cfg: &Config, opts: &RunOpts) -> i32 {
    let suites = match select_suites(cfg, &opts.only, &opts.tier, opts.stale_only) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("ERROR: {e}");
            return 2;
        }
    };
    if suites.is_empty() {
        println!("nothing to run");
        return 0;
    }
    let lamx_required_suites: Vec<&Suite> = suites
        .iter()
        .filter(|s| s.rust_suite.is_some() && (opts.runner == "rust" || s.script.is_none()))
        .collect();
    let lamx_bin = if matches!(opts.runner.as_str(), "rust" | "auto")
        || !lamx_required_suites.is_empty()
    {
        resolve_lamx_bin(&cfg.root)
    } else {
        None
    };
    if !lamx_required_suites.is_empty() {
        let Some(ref bin) = lamx_bin else {
            let reason = if opts.runner == "rust" {
                "`--runner rust` requested"
            } else {
                "Rust-only suite(s) selected"
            };
            eprintln!("ERROR: {reason}, but `lamx` binary was not found (build //crates/lamx:lamx or set LAMX_BIN)");
            return 2;
        };
        for s in &lamx_required_suites {
            let stale = lamx_stale_sources(&cfg.root, bin, s);
            if !stale.is_empty() {
                let shown = if stale.len() > 3 {
                    format!("{} (+{} more)", stale[..3].join(", "), stale.len() - 3)
                } else {
                    stale.join(", ")
                };
                eprintln!(
                    "ERROR: lamx binary `{}` is stale for suite `{}` (newer sources: {shown}). Rebuild with `bazel build --compilation_mode=opt //crates/lamx:lamx` first.",
                    bin.display(),
                    s.id
                );
                return 2;
            }
        }
    }
    let need_python = suites.iter().any(|s| {
        s.script.is_some()
            && !(s.rust_suite.is_some()
                && lamx_bin.as_ref().is_some_and(|b| {
                    opts.runner == "rust"
                        || (opts.runner == "auto" && lamx_stale_sources(&cfg.root, b, s).is_empty())
                }))
    });
    let (lam_bin, pinned) = if need_python {
        resolve_lam_bin(&cfg.root)
    } else {
        (String::new(), false)
    };
    let host = host_info();
    if let Some(ref bin) = lamx_bin
        && (matches!(opts.runner.as_str(), "rust" | "auto") || !lamx_required_suites.is_empty())
    {
        println!("lamx: {} (runner={})", bin.display(), opts.runner);
    }
    if need_python {
        println!(
            "lam: {lam_bin}{}",
            if pinned { "" } else { "  (WARNING: not the commit pinned in laminate.toml)" }
        );
    }
    let mut failed = 0usize;
    let total = suites.len();
    for (i, suite) in suites.iter().enumerate() {
        println!("[{}/{total}] {}: {} ...", i + 1, suite.id, suite.title);
        let meta = match run_suite(cfg, suite, &lam_bin, pinned, &host, &opts.runner, lamx_bin.as_deref()) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("ERROR: {e}");
                return 2;
            }
        };
        if let Err(e) = cfg.dump_json(&format!("{RUNS_DIR}/{}.json", suite.id), &meta) {
            eprintln!("ERROR: {e}");
            return 2;
        }
        let st = meta["status"].as_str().unwrap_or("");
        if st == "skipped" {
            println!("      skipped: {}", meta["skip_reason"].as_str().unwrap_or(""));
            continue;
        }
        let lines = meta["status_lines"].as_array().map(|a| a.as_slice()).unwrap_or(&[]);
        let good = lines
            .iter()
            .filter(|ln| matches!(ln["status"].as_str().unwrap_or("").to_uppercase().as_str(), "PASS" | "MET"))
            .count();
        let bad = lines
            .iter()
            .filter(|ln| matches!(ln["status"].as_str().unwrap_or("").to_uppercase().as_str(), "FAIL" | "MISS" | "GAP"))
            .count();
        println!(
            "      {st} in {:.0} s; status lines: {good} pass, {bad} fail/gap",
            meta["wall_s"].as_f64().unwrap_or(0.0)
        );
        if st != "ok" {
            failed += 1;
            if let Some(tail) = meta.get("log_tail").and_then(|v| v.as_array()) {
                let start = tail.len().saturating_sub(8);
                for ln in &tail[start..] {
                    println!("      | {}", ln.as_str().unwrap_or(""));
                }
            }
            if opts.fail_fast {
                break;
            }
        }
    }
    if failed > 0 { 1 } else { 0 }
}
