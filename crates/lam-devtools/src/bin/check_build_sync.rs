//! CLI entrypoint for Bazel build-graph sync verification (`//bazel:build_graph_sync_test`).

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use lam_devtools::build_sync::check_build_sync;
use lam_devtools::{resolve_cli_path, resolve_repo_root};

fn main() -> ExitCode {
    let mut root_arg: Option<PathBuf> = None;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--root" => {
                let Some(val) = args.next() else {
                    eprintln!("missing value for --root");
                    return ExitCode::from(2);
                };
                root_arg = Some(resolve_cli_path(&val));
            }
            other => {
                eprintln!("unknown argument `{other}`");
                return ExitCode::from(2);
            }
        }
    }

    let root = match resolve_repo_root(root_arg.as_deref()) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ERROR: {e}");
            return ExitCode::FAILURE;
        }
    };

    let summary = check_build_sync(&root);
    if !summary.failures.is_empty() {
        eprintln!(
            "FAILED Bazel build-graph sync check ({} issue(s)):",
            summary.failures.len()
        );
        for f in &summary.failures {
            eprintln!("  - {f}");
        }
        return ExitCode::FAILURE;
    }

    println!(
        "PASS: Bazel build graph is in sync across {} Laminate source file(s), {} kernel corpora, and {} scripts/test_*.py suite(s).",
        summary.checked_modules, summary.checked_corpora, summary.checked_py_tests
    );
    ExitCode::SUCCESS
}
