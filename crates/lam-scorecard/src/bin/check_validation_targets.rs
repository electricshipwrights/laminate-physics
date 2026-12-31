//! CLI binary replacing `scripts/check_validation_targets.py`.

use std::env;
use std::path::PathBuf;
use std::process;

use lam_scorecard::resolve_repo_root;
use lam_scorecard::targets::run_cli;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let repo = match resolve_repo_root(None) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ERROR: {e}");
            process::exit(2);
        }
    };
    let root = args
        .first()
        .map(PathBuf::from)
        .unwrap_or_else(|| repo.clone());
    process::exit(run_cli(&root, &repo));
}
