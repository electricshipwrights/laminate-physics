//! Pure-Rust build, test, packaging, installer, trace-packing, and SQE audit tools
//! replacing the Python infrastructure scripts under `bazel/`, `crates/lamx/`, `scripts/`,
//! and `web/sdf-raymarch/tools/`.

pub mod build_sync;
pub mod parse;
pub mod tar_util;
pub mod verification_coverage;

use std::path::{Path, PathBuf};

/// Resolves the repository root containing `laminate.toml` from an explicit override,
/// `BUILD_WORKSPACE_DIRECTORY`, `TEST_SRCDIR`, current working directory, or executable path.
pub fn resolve_repo_root(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    if let Ok(cwd) = std::env::current_dir()
        && cwd.join("laminate.toml").is_file()
    {
        return Ok(cwd);
    }
    if let Ok(srcdir) = std::env::var("TEST_SRCDIR") {
        let base = PathBuf::from(&srcdir);
        for cand in [base.join("_main"), base.join("laminate_physics"), base] {
            if cand.join("laminate.toml").is_file() {
                return Ok(cand);
            }
        }
    }
    if let Ok(ws) = std::env::var("BUILD_WORKSPACE_DIRECTORY") {
        let p = PathBuf::from(ws);
        if p.join("laminate.toml").is_file() {
            return Ok(p);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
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
