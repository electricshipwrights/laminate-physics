//! CLI binary replacing `scripts/check_validation_targets.py`.

use std::env;
use std::path::PathBuf;
use std::process;

use lam_scorecard::{resolve_repo_root, resolve_user_path};
use lam_scorecard::targets::run_cli;

fn usage(code: i32) -> ! {
    eprintln!("Usage: check_validation_targets [--root <dir> | <dir>]");
    process::exit(code);
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let repo = match resolve_repo_root(None) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ERROR: {e}");
            process::exit(2);
        }
    };
    let mut explicit_root: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-h" || a == "--help" {
            usage(0);
        } else if a == "--root" {
            i += 1;
            let Some(val) = args.get(i) else {
                eprintln!("ERROR: --root requires a directory argument");
                usage(2);
            };
            explicit_root = Some(resolve_user_path(&PathBuf::from(val)));
        } else if let Some(val) = a.strip_prefix("--root=") {
            if val.is_empty() {
                eprintln!("ERROR: --root requires a non-empty directory argument");
                usage(2);
            }
            explicit_root = Some(resolve_user_path(&PathBuf::from(val)));
        } else if a.starts_with('-') {
            eprintln!("ERROR: unknown option `{a}`");
            usage(2);
        } else if explicit_root.is_none() {
            explicit_root = Some(resolve_user_path(&PathBuf::from(a)));
        } else {
            eprintln!("ERROR: unexpected extra argument `{a}`");
            usage(2);
        }
        i += 1;
    }
    let root = explicit_root.unwrap_or_else(|| repo.clone());
    process::exit(run_cli(&root, &repo));
}
