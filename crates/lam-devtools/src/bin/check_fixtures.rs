//! CLI binary replacing `scripts/check_fixtures.py`.

use std::env;
use std::path::PathBuf;
use std::process;

use lam_devtools::check_fixtures::{run_fixture_checks, verify_registered};
use lam_devtools::{resolve_cli_path, resolve_repo_root};

fn usage(code: i32) -> ! {
    eprintln!(
        "Usage: check_fixtures [--repo <dir>] [--only <fixture_or_script>] [--verify-registered <csv>]"
    );
    process::exit(code);
}

fn split_opt(arg: &str) -> (&str, Option<&str>) {
    if arg.starts_with("--")
        && let Some((k, v)) = arg.split_once('=')
    {
        return (k, Some(v));
    }
    (arg, None)
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut only: Vec<String> = Vec::new();
    let mut verify_reg: Option<String> = None;
    let mut explicit_repo: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_opt(&args[i]);
        match flag {
            "-h" | "--help" if inline.is_none() => usage(0),
            "--only" => {
                let v = if let Some(val) = inline {
                    val.to_string()
                } else {
                    i += 1;
                    args.get(i).cloned().unwrap_or_else(|| usage(2))
                };
                only.push(v);
            }
            "--verify-registered" => {
                let v = if let Some(val) = inline {
                    val.to_string()
                } else {
                    i += 1;
                    args.get(i).cloned().unwrap_or_else(|| usage(2))
                };
                verify_reg = Some(v);
            }
            "--repo" => {
                let v = if let Some(val) = inline {
                    val
                } else {
                    i += 1;
                    args.get(i).map(String::as_str).unwrap_or_else(|| usage(2))
                };
                explicit_repo = Some(resolve_cli_path(v));
            }
            _ => {
                eprintln!("unknown option: {}", args[i]);
                usage(2);
            }
        }
        i += 1;
    }

    if let Some(csv) = verify_reg {
        match verify_registered(&csv) {
            Ok(n) => {
                println!(
                    "PASS  scripts/BUILD.bazel registers all {n} SAFE_GENERATORS fixtures."
                );
                process::exit(0);
            }
            Err(e) => {
                eprintln!("FAIL  {e}");
                process::exit(1);
            }
        }
    }

    let root = match resolve_repo_root(explicit_repo.as_deref()) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ERROR: {e}");
            process::exit(2);
        }
    };
    process::exit(run_fixture_checks(&root, &only));
}
