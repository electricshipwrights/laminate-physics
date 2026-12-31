//! CLI entrypoint for V&V [A4] SQE verification coverage & strong-sense spec audit
//! (`//bazel:verification_coverage_test`).

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use lam_devtools::{resolve_cli_path, resolve_repo_root};
use lam_devtools::verification_coverage::{audit_verification_coverage, print_report};

fn main() -> ExitCode {
    let mut show_report = false;
    let mut json_out: Option<PathBuf> = None;
    let mut root_arg: Option<PathBuf> = None;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--report" => show_report = true,
            "--json-out" => {
                let Some(val) = args.next() else {
                    eprintln!("missing value for --json-out");
                    return ExitCode::from(2);
                };
                json_out = Some(resolve_cli_path(&val));
            }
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

    let (report, failures) = audit_verification_coverage(&root);
    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
            && let Err(e) = fs::create_dir_all(parent)
        {
            eprintln!("ERROR creating {}: {e}", parent.display());
            return ExitCode::FAILURE;
        }
        match serde_json::to_string_pretty(&report) {
            Ok(body) => {
                if let Err(e) = fs::write(&out_path, format!("{body}\n")) {
                    eprintln!("ERROR writing {}: {e}", out_path.display());
                    return ExitCode::FAILURE;
                }
            }
            Err(e) => {
                eprintln!("ERROR serializing report: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if show_report {
        print_report(&report);
    }

    if !failures.is_empty() {
        eprintln!("VERIFICATION COVERAGE AUDIT FAILED:");
        for msg in &failures {
            eprintln!("  - {msg}");
        }
        return ExitCode::FAILURE;
    }

    let s = &report["summary"];
    println!(
        "verification_coverage OK: {}/{} active kernels covered ({} known gaps, {} superseded), {}/{} @grad CI ({} known gaps), {} active pipelines, {} strong-sense specs.",
        s["active_regression_covered"],
        s["active_kernels"],
        s["known_coverage_gaps"],
        s["superseded_kernels"],
        s["active_grad_ci_covered"],
        s["active_grad_kernels"],
        s["known_grad_ci_gaps"],
        s["active_pipelines"],
        s["strong_sense_specs"],
    );
    ExitCode::SUCCESS
}
