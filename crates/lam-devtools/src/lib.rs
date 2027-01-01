//! Pure-Rust build, test, packaging, installer, trace-packing, and SQE audit tools
//! replacing the Python infrastructure scripts under `bazel/`, `crates/lamx/`, `scripts/`,
//! and `web/sdf-raymarch/tools/`.

pub mod build_sync;
pub mod check_fixtures;
pub mod fetch_remote_sources;
pub mod grad_primal_guard;
pub mod parse;
pub mod tar_util;
pub mod verification_coverage;

use std::env;
use std::path::{Path, PathBuf};

/// Resolves a CLI path argument, anchoring relative paths against `BUILD_WORKING_DIRECTORY`
/// when invoked via `bazel run` (falling back to `current_dir()`).
pub fn resolve_cli_path(raw: &str) -> PathBuf {
    let p = PathBuf::from(raw);
    if p.is_absolute() {
        return p;
    }
    if let Some(wd) = env::var_os("BUILD_WORKING_DIRECTORY").filter(|v| !v.is_empty()) {
        return PathBuf::from(wd).join(p);
    }
    env::current_dir()
        .map(|cwd| cwd.join(&p))
        .unwrap_or(p)
}

/// Resolves the repository root containing `laminate.toml` from an explicit override,
/// `BUILD_WORKSPACE_DIRECTORY`, `TEST_SRCDIR`, or walking up from `current_dir`.
pub fn resolve_repo_root(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    if let Ok(ws) = env::var("BUILD_WORKSPACE_DIRECTORY")
        && !ws.is_empty()
    {
        let p = PathBuf::from(ws);
        if p.join("laminate.toml").is_file() {
            return Ok(p);
        }
    }
    if let Ok(srcdir) = env::var("TEST_SRCDIR")
        && !srcdir.is_empty()
    {
        let base = PathBuf::from(&srcdir);
        for cand in [base.join("_main"), base.join("laminate_physics"), base] {
            if cand.join("laminate.toml").is_file() {
                return Ok(cand);
            }
        }
    }
    if let Ok(cwd) = env::current_dir() {
        let mut cur = Some(cwd.as_path());
        while let Some(dir) = cur {
            if dir.join("laminate.toml").is_file() {
                return Ok(dir.to_path_buf());
            }
            cur = dir.parent();
        }
    }
    Err("could not locate repository root containing laminate.toml".to_string())
}
