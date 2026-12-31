//! Bazel test runner for Laminate corpora:
//!   - check:        `lam check -all -strict-perf -backend <backend> -corpus <lay> -problems <json>`
//!   - grad:         `lam check -all -grad -strict-perf -backend <backend>` + verifies all `@grad` kernels passed
//!   - compile_only: `lam stats -strict-perf` + per-kernel `lam compile` (for compiled backends)

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use lam_devtools::parse::{extract_grad_kernel_defs, extract_kernel_defs, strip_lam_comments};

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn absolutize(p: &str) -> Result<PathBuf, String> {
    let pb = PathBuf::from(p);
    if pb.is_absolute() {
        Ok(pb)
    } else {
        env::current_dir()
            .map(|cwd| cwd.join(pb))
            .map_err(|e| format!("current_dir: {e}"))
    }
}

fn parse_grad_output(output: &str) -> (bool, BTreeSet<String>, BTreeMap<String, String>) {
    let mut saw_section = false;
    let mut in_section = false;
    let mut passed = BTreeSet::new();
    let mut skipped = BTreeMap::new();

    for line in output.lines() {
        if line.starts_with("=== Exhaustive Gradient & VJP Parity Check") {
            saw_section = true;
            in_section = true;
            continue;
        }
        if !in_section {
            continue;
        }
        if line.starts_with("Grad Summary:") {
            in_section = false;
            continue;
        }
        // Leading whitespace followed by `PASS <name> -> ` or `SKIP <name> (<reason>)`
        if line.starts_with(|c: char| c.is_ascii_whitespace()) {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("PASS")
                && rest.starts_with(|c: char| c.is_ascii_whitespace())
            {
                let rest = rest.trim_start();
                if let Some((name, after)) = rest.split_once(|c: char| c.is_ascii_whitespace())
                    && after.trim_start().starts_with("->")
                {
                    passed.insert(name.to_string());
                    continue;
                }
            }
            if let Some(rest) = trimmed.strip_prefix("SKIP")
                && rest.starts_with(|c: char| c.is_ascii_whitespace())
            {
                let rest = rest.trim_start();
                if let Some((name, after)) = rest.split_once(|c: char| c.is_ascii_whitespace()) {
                    let after = after.trim();
                    if let Some(reason) = after.strip_prefix('(').and_then(|s| s.strip_suffix(')'))
                    {
                        skipped.insert(name.to_string(), reason.to_string());
                    }
                }
            }
        }
    }
    (saw_section, passed, skipped)
}

fn run_streaming(cmd: &[String]) -> Result<(i32, String), String> {
    let mut child = Command::new(&cmd[0])
        .args(&cmd[1..])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed spawning {}: {e}", cmd[0]))?;

    let stdout = child.stdout.take().ok_or("failed capturing stdout")?;
    let stderr = child.stderr.take().ok_or("failed capturing stderr")?;
    let collected = Mutex::new(String::new());
    let io_lock = Mutex::new(());

    std::thread::scope(|s| {
        let h_out = s.spawn(|| {
            let reader = BufReader::new(stdout);
            for line in reader.lines().map_while(Result::ok) {
                {
                    let _g = io_lock.lock().unwrap_or_else(|e| e.into_inner());
                    let _ = writeln!(std::io::stdout(), "{line}");
                    let _ = std::io::stdout().flush();
                }
                let mut buf = collected.lock().unwrap_or_else(|e| e.into_inner());
                buf.push_str(&line);
                buf.push('\n');
            }
        });
        let h_err = s.spawn(|| {
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                {
                    let _g = io_lock.lock().unwrap_or_else(|e| e.into_inner());
                    let _ = writeln!(std::io::stdout(), "{line}");
                    let _ = std::io::stdout().flush();
                }
                let mut buf = collected.lock().unwrap_or_else(|e| e.into_inner());
                buf.push_str(&line);
                buf.push('\n');
            }
        });
        let _ = h_out.join();
        let _ = h_err.join();
    });

    let status = child.wait().map_err(|e| format!("wait child: {e}"))?;
    let code = status.code().unwrap_or(1);
    let out = collected.into_inner().unwrap_or_else(|e| e.into_inner());
    Ok((code, out))
}

fn run() -> Result<i32, String> {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let mut mode = String::new();
    let mut lam = String::new();
    let mut corpus = String::new();
    let mut problems = String::new();
    let mut backend = String::new();
    let mut no_strict_perf = false;

    let mut i = 0;
    while i < raw_args.len() {
        match raw_args[i].as_str() {
            "--no-strict-perf" => {
                no_strict_perf = true;
                i += 1;
            }
            "--lam" => {
                i += 1;
                lam = raw_args.get(i).ok_or("missing --lam value")?.clone();
                i += 1;
            }
            "--corpus" => {
                i += 1;
                corpus = raw_args.get(i).ok_or("missing --corpus value")?.clone();
                i += 1;
            }
            "--problems" => {
                i += 1;
                problems = raw_args.get(i).ok_or("missing --problems value")?.clone();
                i += 1;
            }
            "--backend" => {
                i += 1;
                backend = raw_args.get(i).ok_or("missing --backend value")?.clone();
                i += 1;
            }
            m @ ("check" | "grad" | "compile_only") if mode.is_empty() => {
                mode = m.to_string();
                i += 1;
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
    }

    if mode.is_empty() || lam.is_empty() || corpus.is_empty() {
        return Err("usage: lam_test_runner <check|grad|compile_only> --lam <bin> --corpus <lay> [--problems <json>] [--backend <b>] [--no-strict-perf]".to_string());
    }

    let strict_perf = !no_strict_perf;
    let lam_abs = absolutize(&lam)?.to_string_lossy().into_owned();

    match mode.as_str() {
        "check" => {
            if problems.is_empty() || backend.is_empty() {
                return Err("check mode requires --problems and --backend".to_string());
            }
            let mut cmd = vec![lam_abs, "check".to_string(), "-all".to_string()];
            if strict_perf {
                cmd.push("-strict-perf".to_string());
            }
            cmd.extend([
                "-backend".to_string(),
                backend,
                "-corpus".to_string(),
                corpus,
                "-problems".to_string(),
                problems,
            ]);
            let status = Command::new(&cmd[0])
                .args(&cmd[1..])
                .status()
                .map_err(|e| format!("spawn lam check: {e}"))?;
            Ok(status.code().unwrap_or(1))
        }
        "grad" => {
            if problems.is_empty() {
                return Err("grad mode requires --problems".to_string());
            }
            let eff_backend = if backend.is_empty() {
                "c".to_string()
            } else {
                backend
            };
            let lay_src = fs::read_to_string(Path::new(&corpus))
                .map_err(|e| format!("read {corpus}: {e}"))?;
            let grad_kernels = extract_grad_kernel_defs(&strip_lam_comments(&lay_src));
            if grad_kernels.is_empty() {
                eprintln!("ERROR: {corpus} has no @grad kernels");
                return Ok(1);
            }
            println!(
                "=== @grad {corpus} ({} kernel(s): {}) ===",
                grad_kernels.len(),
                grad_kernels.join(", ")
            );
            let mut cmd = vec![
                lam_abs,
                "check".to_string(),
                "-all".to_string(),
                "-grad".to_string(),
            ];
            if strict_perf {
                cmd.push("-strict-perf".to_string());
            }
            cmd.extend([
                "-backend".to_string(),
                eff_backend,
                "-corpus".to_string(),
                corpus.clone(),
                "-problems".to_string(),
                problems,
            ]);
            let (rc, output) = run_streaming(&cmd)?;
            if rc != 0 {
                return Ok(rc);
            }
            let (saw_section, passed, skipped) = parse_grad_output(&output);
            if !saw_section {
                eprintln!(
                    "ERROR: {corpus}: lam check -grad exited 0 without Exhaustive Gradient section"
                );
                return Ok(1);
            }
            let missing: Vec<&String> = grad_kernels
                .iter()
                .filter(|k| !passed.contains(*k))
                .collect();
            if !missing.is_empty() {
                let details: Vec<String> = missing
                    .iter()
                    .map(|k| {
                        let why = skipped
                            .get(*k)
                            .map(String::as_str)
                            .unwrap_or("not reported by lam check -grad");
                        format!("{k} ({why})")
                    })
                    .collect();
                eprintln!(
                    "ERROR: {corpus}: @grad kernel(s) skipped/unverified: {}",
                    details.join(", ")
                );
                return Ok(1);
            }
            println!(
                "Verified all {}/{} @grad kernel(s) passed.",
                grad_kernels.len(),
                grad_kernels.len()
            );
            Ok(0)
        }
        "compile_only" => {
            let eff_backend = if backend.is_empty() {
                "vm".to_string()
            } else {
                backend
            };
            let lay_src = fs::read_to_string(Path::new(&corpus))
                .map_err(|e| format!("read {corpus}: {e}"))?;
            let kernels = extract_kernel_defs(&strip_lam_comments(&lay_src));
            if kernels.is_empty() {
                eprintln!("ERROR: {corpus} contains no kernel defs");
                return Ok(1);
            }
            let mut stats_cmd = vec![lam_abs.clone(), "stats".to_string()];
            if strict_perf {
                stats_cmd.push("-strict-perf".to_string());
            }
            stats_cmd.extend(["-corpus".to_string(), corpus.clone()]);
            let (st_rc, _) = run_streaming(&stats_cmd)?;
            if st_rc != 0 {
                return Ok(st_rc);
            }
            if eff_backend != "vm" {
                let stamp = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0);
                for (idx, kernel) in kernels.iter().enumerate() {
                    let out_dir = env::temp_dir().join(format!(
                        "lam_compile_{}_{}_{}_{}",
                        kernel,
                        std::process::id(),
                        stamp,
                        idx
                    ));
                    fs::create_dir_all(&out_dir)
                        .map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
                    let _guard = TempDirGuard(out_dir.clone());
                    let st = Command::new(&lam_abs)
                        .args([
                            "compile",
                            "-corpus",
                            &corpus,
                            "-entry",
                            kernel,
                            "-out",
                            &out_dir.to_string_lossy(),
                        ])
                        .status()
                        .map_err(|e| format!("spawn lam compile: {e}"))?;
                    if !st.success() {
                        return Ok(st.code().unwrap_or(1));
                    }
                }
            }
            Ok(0)
        }
        _ => Ok(2),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(0) => ExitCode::SUCCESS,
        Ok(code) => ExitCode::from(code as u8),
        Err(e) => {
            eprintln!("lam_test_runner error: {e}");
            ExitCode::FAILURE
        }
    }
}
