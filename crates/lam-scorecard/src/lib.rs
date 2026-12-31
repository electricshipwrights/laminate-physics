//! Pure-Rust verification & validation scorecard engine replacing `scripts/scorecard.py`,
//! `scripts/scorecard_suites.py`, and `scripts/check_validation_targets.py`.

pub mod engine;
pub mod extractors;
pub mod fmt_py;
pub mod jval;
pub mod sha256;
pub mod suites;
pub mod targets;

use std::env;
use std::path::{Path, PathBuf};

/// Resolves the repository root containing `laminate.toml`.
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
