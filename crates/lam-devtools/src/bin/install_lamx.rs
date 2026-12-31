//! Install standalone `lamx` + validation data onto `$PATH` (macOS & Linux).
//!
//! Native Rust replacement for `scripts/install_lamx.py`.

use std::collections::BTreeSet;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use lam_devtools::tar_util::read_tar_gz;
use serde_json::Value;

fn expand_tilde(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/")
        && let Some(home) = env::var_os("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    if raw == "~"
        && let Some(home) = env::var_os("HOME")
    {
        return PathBuf::from(home);
    }
    PathBuf::from(raw)
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

fn resolve_user_path(raw: &str) -> Result<PathBuf, String> {
    let p = expand_tilde(raw);
    if p.is_absolute() {
        return Ok(normalize_lexical(&p));
    }
    let base = env::var_os("BUILD_WORKING_DIRECTORY")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    Ok(normalize_lexical(&base.join(p)))
}

fn find_runfiles_tar() -> Option<PathBuf> {
    let rel_default = Path::new("crates/lamx/lamx-dist.tar.gz");
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(env_tar) = env::var_os("LAMX_DIST_TAR").filter(|v| !v.is_empty()) {
        candidates.push(PathBuf::from(&env_tar));
    }
    if let Some(rf) = env::var_os("RUNFILES_DIR").or_else(|| env::var_os("TEST_SRCDIR")) {
        let base = PathBuf::from(rf);
        for sub in ["_main", "laminate_physics", ""] {
            let dir = if sub.is_empty() {
                base.clone()
            } else {
                base.join(sub)
            };
            if let Some(env_tar) = env::var_os("LAMX_DIST_TAR").filter(|v| !v.is_empty()) {
                candidates.push(dir.join(&env_tar));
            }
            candidates.push(dir.join(rel_default));
        }
    }
    if let Ok(exe) = env::current_exe() {
        let runfiles_dir = PathBuf::from(format!("{}.runfiles", exe.display()));
        for sub in ["_main", "laminate_physics"] {
            candidates.push(runfiles_dir.join(sub).join(rel_default));
        }
        if let Some(exe_dir) = exe.parent() {
            candidates.push(exe_dir.join("lamx-dist.tar.gz"));
        }
    }
    if let Ok(cwd) = env::current_dir() {
        candidates.push(cwd.join(rel_default));
    }
    candidates.into_iter().find(|p| p.is_file())
}

fn build_dist_tar() -> Result<PathBuf, String> {
    let ws = env::var_os("BUILD_WORKSPACE_DIRECTORY")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    eprintln!("Building optimized lamx distribution: bazel build -c opt //crates/lamx:lamx_dist");
    let st = Command::new("bazel")
        .args(["build", "-c", "opt", "//crates/lamx:lamx_dist"])
        .current_dir(&ws)
        .status()
        .map_err(|e| format!("failed running bazel: {e}"))?;
    if !st.success() {
        return Err(format!("bazel build failed with {st}"));
    }
    let tar_path = ws.join("bazel-bin/crates/lamx/lamx-dist.tar.gz");
    if !tar_path.is_file() {
        return Err(format!(
            "Expected built distribution archive at {}",
            tar_path.display()
        ));
    }
    Ok(tar_path)
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn atomic_write_file(dest: &Path, data: &[u8], mode: u32) -> Result<(), String> {
    let parent = dest
        .parent()
        .ok_or_else(|| format!("invalid dest path {}", dest.display()))?;
    fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    let name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{name}.tmp.{}_{}_{}", std::process::id(), stamp, seq));

    let write_res = (|| -> Result<(), String> {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
        f.write_all(data)
            .map_err(|e| format!("write {}: {e}", tmp_path.display()))?;
        f.flush()
            .map_err(|e| format!("flush {}: {e}", tmp_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&tmp_path, fs::Permissions::from_mode(mode))
                .map_err(|e| format!("chmod {}: {e}", tmp_path.display()))?;
        }
        fs::rename(&tmp_path, dest)
            .map_err(|e| format!("rename {} -> {}: {e}", tmp_path.display(), dest.display()))?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

fn canonicalize_existing_ancestor(path: &Path) -> Result<PathBuf, String> {
    let mut cur = path.to_path_buf();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while !cur.exists() {
        let Some(name) = cur.file_name().map(|n| n.to_os_string()) else {
            break;
        };
        tail.push(name);
        if !cur.pop() {
            break;
        }
    }
    let mut base = if cur.exists() {
        fs::canonicalize(&cur).map_err(|e| format!("canonicalize {}: {e}", cur.display()))?
    } else {
        cur
    };
    for seg in tail.into_iter().rev() {
        base.push(seg);
    }
    Ok(base)
}

fn install_from_tar(tar_path: &Path, prefix: &Path) -> Result<(PathBuf, usize), String> {
    let resolved_prefix = canonicalize_existing_ancestor(prefix)?;
    let entries = read_tar_gz(tar_path)?;
    let mut staged: Vec<(PathBuf, Vec<u8>, u32)> = Vec::with_capacity(entries.len());
    let mut seen_rel = BTreeSet::new();

    for entry in entries {
        let raw_path = entry.path.replace('\\', "/");
        let rel = Path::new(&raw_path);
        if rel.is_absolute() {
            return Err(format!("Unsafe archive entry path: `{}`", entry.path));
        }
        let mut norm_parts: Vec<String> = Vec::new();
        for comp in rel.components() {
            match comp {
                Component::CurDir => {}
                Component::Normal(seg) => norm_parts.push(seg.to_string_lossy().into_owned()),
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(format!("Unsafe archive entry path: `{}`", entry.path));
                }
            }
        }
        if norm_parts.is_empty() {
            return Err(format!("Unsafe empty archive entry path: `{}`", entry.path));
        }
        let rel_posix = norm_parts.join("/");
        let mut dest = resolved_prefix.clone();
        for part in &norm_parts {
            dest.push(part);
            if let Ok(meta) = fs::symlink_metadata(&dest)
                && meta.file_type().is_symlink()
            {
                return Err(format!(
                    "Refusing to traverse or overwrite symlink inside prefix: {}",
                    dest.display()
                ));
            }
        }
        if !dest.starts_with(&resolved_prefix) || dest == resolved_prefix {
            return Err(format!("Archive entry escapes prefix: `{}`", entry.path));
        }
        let mode = if rel_posix == "bin/lamx" {
            0o755
        } else {
            0o644
        };
        seen_rel.insert(rel_posix);
        staged.push((dest, entry.data, mode));
    }

    if !seen_rel.contains("bin/lamx") {
        return Err(format!(
            "Archive {} did not contain bin/lamx",
            tar_path.display()
        ));
    }
    if !seen_rel.contains("share/lamx/validation/baselines.json") {
        return Err(format!(
            "Archive {} did not contain share/lamx/validation/baselines.json",
            tar_path.display()
        ));
    }

    let validation_dir = resolved_prefix.join("share/lamx/validation");
    if let Ok(meta) = fs::symlink_metadata(&validation_dir) {
        if meta.file_type().is_dir() {
            fs::remove_dir_all(&validation_dir)
                .map_err(|e| format!("remove {}: {e}", validation_dir.display()))?;
        } else {
            fs::remove_file(&validation_dir)
                .map_err(|e| format!("remove {}: {e}", validation_dir.display()))?;
        }
    }

    let count = staged.len();
    for (dest, data, mode) in staged {
        atomic_write_file(&dest, &data, mode)?;
    }

    Ok((resolved_prefix.join("bin/lamx"), count))
}

fn is_on_path(bin_dir: &Path) -> bool {
    let Ok(bin_real) = fs::canonicalize(bin_dir) else {
        return false;
    };
    let Some(path_var) = env::var_os("PATH") else {
        return false;
    };
    for entry in env::split_paths(&path_var) {
        if let Ok(canon) = fs::canonicalize(expand_tilde(&entry.to_string_lossy()))
            && canon == bin_real
        {
            return true;
        }
    }
    false
}

fn run() -> Result<(), String> {
    let mut prefix_arg: Option<String> = None;
    let mut dist_tar_arg: Option<String> = None;
    let mut install_skill: Option<String> = None;
    let mut skip_doctor = false;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--prefix" => prefix_arg = Some(args.next().ok_or("missing --prefix value")?),
            "--dist-tar" => dist_tar_arg = Some(args.next().ok_or("missing --dist-tar value")?),
            "--install-skill" => {
                let target = args.next().ok_or("missing --install-skill value")?;
                if !matches!(target.as_str(), "agents" | "claude" | "gemini" | "all") {
                    return Err(format!(
                        "invalid --install-skill target `{target}` (expected agents|claude|gemini|all)"
                    ));
                }
                install_skill = Some(target);
            }
            "--skip-doctor" => skip_doctor = true,
            other => return Err(format!("unknown argument `{other}`")),
        }
    }

    let tar_path = if let Some(ref raw) = dist_tar_arg {
        let p = resolve_user_path(raw)?;
        if !p.is_file() {
            return Err(format!("distribution archive not found: {}", p.display()));
        }
        p
    } else {
        match find_runfiles_tar() {
            Some(p) => p,
            None => build_dist_tar()?,
        }
    };

    let raw_prefix = prefix_arg
        .filter(|s| !s.trim().is_empty())
        .or_else(|| env::var("LAMX_PREFIX").ok().filter(|s| !s.trim().is_empty()))
        .unwrap_or_else(|| {
            env::var("HOME")
                .map(|h| format!("{h}/.local"))
                .unwrap_or_else(|_| ".local".to_string())
        });
    let prefix = resolve_user_path(&raw_prefix)?;
    let (lamx_bin, count) = install_from_tar(&tar_path, &prefix)?;
    println!("Installed lamx ({count} files) into {}", prefix.display());
    println!("  binary:     {}", lamx_bin.display());
    println!("  data/skill: {}", prefix.join("share/lamx").display());

    if let Some(ref target) = install_skill {
        let st = Command::new(&lamx_bin)
            .args(["skill", "--install", "--target", target])
            .status()
            .map_err(|e| format!("run lamx skill: {e}"))?;
        if !st.success() {
            return Err(format!("lamx skill --install failed with {st}"));
        }
    }

    let bin_dir = prefix.join("bin");
    if !is_on_path(&bin_dir) {
        println!(
            "\nNote: {} is not currently on your $PATH. Add it with:",
            bin_dir.display()
        );
        println!("  export PATH=\"{}:$PATH\"", bin_dir.display());
    }

    if !skip_doctor {
        println!("\nRunning `lamx doctor --strict` from /tmp to verify standalone installation:");
        let make_doctor_cmd = |extra: &[&str]| {
            let mut cmd = Command::new(&lamx_bin);
            cmd.current_dir(env::temp_dir());
            for k in [
                "BUILD_WORKSPACE_DIRECTORY",
                "BUILD_WORKING_DIRECTORY",
                "TEST_SRCDIR",
                "RUNFILES_DIR",
                "LAMX_DATA_DIR",
            ] {
                cmd.env_remove(k);
            }
            cmd.args(extra);
            cmd
        };

        let st = make_doctor_cmd(&["doctor", "--strict"])
            .status()
            .map_err(|e| format!("run lamx doctor: {e}"))?;
        if !st.success() {
            return Err(format!("lamx doctor --strict failed with {st}"));
        }

        let out = make_doctor_cmd(&["--json", "doctor", "--strict"])
            .output()
            .map_err(|e| format!("run lamx --json doctor: {e}"))?;
        if !out.status.success() {
            return Err(format!("lamx --json doctor --strict failed: {}", out.status));
        }
        let doc: Value = serde_json::from_slice(&out.stdout)
            .map_err(|e| format!("parse doctor json: {e}"))?;
        let expected_share = fs::canonicalize(prefix.join("share/lamx"))
            .map_err(|e| format!("canonicalize share/lamx: {e}"))?;
        let actual_raw = doc["validation_data_root"].as_str().unwrap_or("");
        let actual_share = fs::canonicalize(actual_raw)
            .map_err(|e| format!("canonicalize validation_data_root `{actual_raw}`: {e}"))?;
        if actual_share != expected_share {
            return Err(format!(
                "Installed lamx resolved validation data to {}, expected {}",
                actual_share.display(),
                expected_share.display()
            ));
        }
    }

    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
