//! Pure-Rust port of `scripts/check_fixtures.py`: verifies that deterministic fixture
//! generators reproduce the checked-in `problems*.json` files without mutating the working tree.

use std::collections::{BTreeSet, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug)]
pub struct FixtureGen {
    pub script: &'static str,
    pub args: &'static [&'static str],
    pub fixture: &'static str,
    pub tol: f64,
}

/// Deterministic fixture generators checked in CI.
/// Omitted due to external toolchain requirement:
/// - `scripts/gen_sdf_brick_fixtures.mjs` (requires Node.js + sibling `../network-surface`)
pub const SAFE_GENERATORS: &[FixtureGen] = &[
    FixtureGen { script: "scripts/gen_stdlib_problems.py", args: &[], fixture: "stdlib/problems.json", tol: 1e-12 },
    FixtureGen { script: "scripts/gen_lam_hydro.py", args: &[], fixture: "lam_hydro/problems.json", tol: 1e-12 },
    FixtureGen { script: "scripts/gen_hull_roll_opt.py", args: &["--gen-fixtures"], fixture: "lam_hydro/problems_hull_roll_opt.json", tol: 1e-12 },
    FixtureGen { script: "scripts/gen_lam_les.py", args: &[], fixture: "lam_les/problems.json", tol: 1e-12 },
    FixtureGen { script: "scripts/gen_lam_vof.py", args: &[], fixture: "lam_vof/problems.json", tol: 1e-12 },
    FixtureGen { script: "scripts/gen_lam_interfoam.py", args: &[], fixture: "lam_interfoam/problems.json", tol: 1e-12 },
    FixtureGen { script: "scripts/gen_lam_seakeeping.py", args: &[], fixture: "lam_seakeeping/problems.json", tol: 1e-12 },
    FixtureGen { script: "scripts/gen_sdf_foil_fixtures.py", args: &[], fixture: "lam_sdf_foil/problems.json", tol: 1e-12 },
    FixtureGen { script: "scripts/gen_lam_hullwave.py", args: &[], fixture: "lam_hullwave/problems.json", tol: 1e-5 },
    FixtureGen { script: "scripts/gen_lam_hullwave_rk4.py", args: &[], fixture: "lam_hullwave/problems_rk4.json", tol: 1e-5 },
    FixtureGen { script: "scripts/gen_lam_hullwave_coupled.py", args: &[], fixture: "lam_hullwave/problems_coupled.json", tol: 1e-5 },
    FixtureGen { script: "scripts/gen_lam_hullwave_steady.py", args: &[], fixture: "lam_hullwave/problems_steady.json", tol: 1e-5 },
    FixtureGen { script: "scripts/gen_lam_hullwave_grad.py", args: &["--only-0dof"], fixture: "lam_hullwave/problems_grad.json", tol: 1e-8 },
    FixtureGen { script: "scripts/gen_lam_hullwave_grad.py", args: &["--only-2dof"], fixture: "lam_hullwave/problems_grad_2dof.json", tol: 1e-8 },
    FixtureGen { script: "scripts/gen_lam_hullwave_grad_foiling.py", args: &[], fixture: "lam_hullwave/problems_grad_foiling.json", tol: 1e-8 },
    FixtureGen { script: "scripts/gen_lam_hullwave_grad_td.py", args: &[], fixture: "lam_hullwave/problems_grad_td.json", tol: 1e-8 },
    FixtureGen { script: "scripts/gen_lam_hullwave_surface.py", args: &[], fixture: "lam_hullwave/problems_surface.json", tol: 1e-5 },
    FixtureGen { script: "scripts/gen_lam_hullwave_vlm.py", args: &[], fixture: "lam_hullwave/problems_vlm.json", tol: 1e-10 },
    FixtureGen { script: "scripts/gen_lam_hullwave_vlm_grad.py", args: &[], fixture: "lam_hullwave/problems_vlm_grad.json", tol: 1e-10 },
];

fn value_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Structurally and numerically compares two JSON values matching `check_fixtures.py` semantics.
/// Returns `Ok(max_rel_diff)` on match or `Err(message)` on mismatch.
pub fn compare_json(a: &Value, b: &Value, tol: f64, path: &str) -> Result<f64, String> {
    match (a, b) {
        (Value::Bool(ba), Value::Bool(bb)) => {
            if ba != bb {
                Err(format!("{path}: {ba} != {bb}"))
            } else {
                Ok(0.0)
            }
        }
        (Value::Number(na), Value::Number(nb)) => {
            if let (Some(ia), Some(ib)) = (na.as_i64(), nb.as_i64()) {
                return if ia != ib {
                    Err(format!("{path}: {ia} != {ib}"))
                } else {
                    Ok(0.0)
                };
            }
            if let (Some(ua), Some(ub)) = (na.as_u64(), nb.as_u64()) {
                return if ua != ub {
                    Err(format!("{path}: {ua} != {ub}"))
                } else {
                    Ok(0.0)
                };
            }
            let fa = na.as_f64().ok_or_else(|| format!("{path}: invalid float {na}"))?;
            let fb = nb.as_f64().ok_or_else(|| format!("{path}: invalid float {nb}"))?;
            let diff = (fa - fb).abs();
            let scale = 1.0_f64.max(fa.abs()).max(fb.abs());
            if diff > tol * scale || diff.is_nan() {
                return Err(format!(
                    "{path}: checked-in {fa:?} vs regenerated {fb:?} (diff={diff:.3e}, tol={tol:.1e})"
                ));
            }
            Ok(diff / scale)
        }
        (Value::Object(oa), Value::Object(ob)) => {
            let ka: BTreeSet<&String> = oa.keys().collect();
            let kb: BTreeSet<&String> = ob.keys().collect();
            if ka != kb {
                let missing: Vec<&str> = ka.difference(&kb).map(|s| s.as_str()).collect();
                let extra: Vec<&str> = kb.difference(&ka).map(|s| s.as_str()).collect();
                return Err(format!(
                    "{path}: key mismatch (missing={missing:?}, extra={extra:?})"
                ));
            }
            let mut max_rel = 0.0_f64;
            for (k, va) in oa {
                let rel = compare_json(va, &ob[k], tol, &format!("{path}.{k}"))?;
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            Ok(max_rel)
        }
        (Value::Array(aa), Value::Array(ab)) => {
            if aa.len() != ab.len() {
                return Err(format!("{path}: length {} != {}", aa.len(), ab.len()));
            }
            let mut max_rel = 0.0_f64;
            for (i, (x, y)) in aa.iter().zip(ab.iter()).enumerate() {
                let rel = compare_json(x, y, tol, &format!("{path}[{i}]"))?;
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            Ok(max_rel)
        }
        (Value::String(sa), Value::String(sb)) => {
            if sa != sb {
                Err(format!("{path}: {sa:?} != {sb:?}"))
            } else {
                Ok(0.0)
            }
        }
        (Value::Null, Value::Null) => Ok(0.0),
        _ => Err(format!(
            "{path}: type {} != {}",
            value_type_name(a),
            value_type_name(b)
        )),
    }
}

/// Verifies that a comma-separated list of registered fixture paths matches `SAFE_GENERATORS`.
pub fn verify_registered(registered_csv: &str) -> Result<usize, String> {
    let expected: BTreeSet<&str> = SAFE_GENERATORS.iter().map(|g| g.fixture).collect();
    let registered_vec: Vec<&str> = registered_csv
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let registered: BTreeSet<&str> = registered_vec.iter().copied().collect();
    if registered.len() != registered_vec.len() {
        return Err("duplicate fixture entries in registered list".to_string());
    }
    if expected != registered {
        let missing: Vec<&str> = expected.difference(&registered).copied().collect();
        let extra: Vec<&str> = registered.difference(&expected).copied().collect();
        let mut msg = String::from(
            "scripts/BUILD.bazel per-fixture targets out of sync with SAFE_GENERATORS:",
        );
        if !missing.is_empty() {
            msg.push_str(&format!("\n  missing in BUILD.bazel: {missing:?}"));
        }
        if !extra.is_empty() {
            msg.push_str(&format!("\n  extra in BUILD.bazel:   {extra:?}"));
        }
        return Err(msg);
    }
    Ok(expected.len())
}

fn ensure_user_writable(p: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(p) {
            let mut perms = meta.permissions();
            let mode = perms.mode();
            if mode & 0o200 == 0 {
                perms.set_mode(mode | 0o200);
                let _ = fs::set_permissions(p, perms);
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = p;
    }
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("mkdir {}: {e}", dst.display()))?;
    let entries = fs::read_dir(src).map_err(|e| format!("readdir {}: {e}", src.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("readdir entry {}: {e}", src.display()))?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == "__pycache__" || name_str.ends_with(".pyc") {
            continue;
        }
        let sp = entry.path();
        let dp = dst.join(&name);
        let sym_meta = fs::symlink_metadata(&sp)
            .map_err(|e| format!("lstat {}: {e}", sp.display()))?;
        if sym_meta.file_type().is_symlink() {
            // Skip broken symlinks and directory symlinks (avoids cycles); follow file symlinks
            // (e.g., Bazel runfiles source symlinks) and copy their contents cleanly.
            let Ok(target_meta) = fs::metadata(&sp) else {
                continue;
            };
            if target_meta.is_file() {
                fs::copy(&sp, &dp).map_err(|e| {
                    format!("copy {} -> {}: {e}", sp.display(), dp.display())
                })?;
                ensure_user_writable(&dp);
            }
        } else if sym_meta.is_dir() {
            copy_dir_recursive(&sp, &dp)?;
        } else if sym_meta.is_file() {
            fs::copy(&sp, &dp).map_err(|e| {
                format!("copy {} -> {}: {e}", sp.display(), dp.display())
            })?;
            ensure_user_writable(&dp);
        }
    }
    Ok(())
}

fn stage_scratch_repo(root: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("mkdir {}: {e}", dst.display()))?;
    let toml_src = root.join("laminate.toml");
    let toml_dst = dst.join("laminate.toml");
    fs::copy(&toml_src, &toml_dst)
        .map_err(|e| format!("copy {}: {e}", toml_src.display()))?;
    ensure_user_writable(&toml_dst);
    for name in ["scripts", "stdlib", "validation"] {
        let src = root.join(name);
        if src.is_dir() {
            copy_dir_recursive(&src, &dst.join(name))?;
        }
    }
    let mut lam_dirs: Vec<PathBuf> = fs::read_dir(root)
        .map_err(|e| format!("readdir {}: {e}", root.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("lam_"))
        })
        .collect();
    lam_dirs.sort();
    for dir in lam_dirs {
        let base = dir.file_name().unwrap();
        copy_dir_recursive(&dir, &dst.join(base))?;
    }
    Ok(())
}

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(prefix: &str) -> Result<Self, String> {
        let base = env::var_os("TEST_TMPDIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(env::temp_dir);
        fs::create_dir_all(&base).map_err(|e| format!("mkdir {}: {e}", base.display()))?;
        for _ in 0..16 {
            let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let path = base.join(format!("{prefix}{}_{}_{}", std::process::id(), seq, stamp));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("mkdir {}: {e}", path.display())),
            }
        }
        Err("failed to create unique scratch directory".to_string())
    }
}

fn absolutize_tool_path(raw: String) -> String {
    let p = Path::new(&raw);
    if p.is_absolute() || !raw.contains(std::path::MAIN_SEPARATOR) && !raw.contains('/') {
        return raw;
    }
    env::current_dir()
        .map(|cwd| cwd.join(p).to_string_lossy().to_string())
        .unwrap_or(raw)
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn run_fixture_checks(root: &Path, only: &[String]) -> i32 {
    let selected: Vec<FixtureGen> = if only.is_empty() {
        SAFE_GENERATORS.to_vec()
    } else {
        let mut wanted: HashSet<String> = HashSet::new();
        for item in only {
            for part in item.split(',') {
                let p = part.trim();
                if !p.is_empty() {
                    wanted.insert(p.to_string());
                }
            }
        }
        let sel: Vec<FixtureGen> = SAFE_GENERATORS
            .iter()
            .copied()
            .filter(|g| wanted.contains(g.fixture) || wanted.contains(g.script))
            .collect();
        let matched: HashSet<&str> = sel
            .iter()
            .flat_map(|g| [g.fixture, g.script])
            .collect();
        let mut unknown: Vec<&String> = wanted
            .iter()
            .filter(|w| !matched.contains(w.as_str()))
            .collect();
        unknown.sort();
        if !unknown.is_empty() {
            eprintln!("FAIL  Unknown --only fixture target(s): {unknown:?}");
            return 2;
        }
        if sel.is_empty() {
            eprintln!("FAIL  --only specified no fixture targets.");
            return 2;
        }
        sel
    };

    let python = absolutize_tool_path(
        env::var("PYTHON3_BIN")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "python3".to_string()),
    );

    let resolved_lam = match env::var("LAM_BIN") {
        Ok(v) if !v.trim().is_empty() => Some(absolutize_tool_path(v)),
        Ok(_) => None, // Explicitly cleared (e.g. needs_lam = False)
        Err(_) => {
            let (cand, pinned) = lam_scorecard::engine::resolve_lam_bin(root);
            if pinned || Path::new(&cand).is_file() {
                Some(absolutize_tool_path(cand))
            } else {
                None
            }
        }
    };

    let scratch = match ScratchDir::new("lam_fixture_check_") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("FAIL  create scratch dir: {e}");
            return 1;
        }
    };
    if let Err(e) = stage_scratch_repo(root, &scratch.0) {
        eprintln!("FAIL  stage scratch repo: {e}");
        return 1;
    }

    let mut failures: Vec<String> = Vec::new();
    for g in &selected {
        let orig_path = root.join(g.fixture);
        let regen_path = scratch.0.join(g.fixture);
        let orig_data: Value = match fs::read_to_string(&orig_path)
            .map_err(|e| e.to_string())
            .and_then(|s| serde_json::from_str(&s).map_err(|e| e.to_string()))
        {
            Ok(v) => v,
            Err(e) => {
                eprintln!("FAIL  read checked-in {}: {e}", g.fixture);
                failures.push(format!("{} (read checked-in failed)", g.fixture));
                continue;
            }
        };

        // Remove the staged copy of the target fixture before running the generator so a no-op
        // generator cannot falsely pass by leaving the checked-in file untouched.
        let _ = fs::remove_file(&regen_path);

        let label = if g.args.is_empty() {
            g.script.to_string()
        } else {
            format!("{} {}", g.script, g.args.join(" "))
        };
        let mut cmd = Command::new(&python);
        cmd.arg(scratch.0.join(g.script))
            .args(g.args)
            .current_dir(&scratch.0);
        if let Some(ref lam) = resolved_lam {
            cmd.env("LAM_BIN", lam);
        }
        let output = match cmd.output() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("FAIL  {label} (spawn error: {e})");
                failures.push(format!("{label} (spawn error)"));
                continue;
            }
        };
        if !output.status.success() {
            let code = output.status.code().unwrap_or(-1);
            eprintln!("FAIL  {label} (exit {code})");
            let stderr = String::from_utf8_lossy(&output.stderr);
            if !stderr.is_empty() {
                let tail: String = stderr
                    .chars()
                    .rev()
                    .take(1000)
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect();
                eprintln!("{tail}");
            }
            failures.push(format!("{label} (exit {code})"));
            continue;
        }

        let regen_data: Value = match fs::read_to_string(&regen_path)
            .map_err(|e| e.to_string())
            .and_then(|s| serde_json::from_str(&s).map_err(|e| e.to_string()))
        {
            Ok(v) => v,
            Err(e) => {
                eprintln!("FAIL  read regenerated {}: {e}", g.fixture);
                failures.push(format!("{label} -> {} (read regenerated failed)", g.fixture));
                continue;
            }
        };

        match compare_json(&orig_data, &regen_data, g.tol, "$") {
            Ok(max_rel) => {
                println!(
                    "PASS  {:<46} -> {:<32} (max_rel={max_rel:.2e}, tol={:.0e})",
                    label, g.fixture, g.tol
                );
            }
            Err(err) => {
                eprintln!("FAIL  {label} -> {}: {err}", g.fixture);
                failures.push(format!("{label} -> {}: {err}", g.fixture));
            }
        }
    }

    if !failures.is_empty() {
        println!(
            "\nFAILED {}/{} fixture generator checks:",
            failures.len(),
            selected.len()
        );
        for f in &failures {
            println!("  - {f}");
        }
        return 1;
    }

    println!(
        "\nAll {} deterministic fixture generator(s) match checked-in fixtures.",
        selected.len()
    );
    0
}
