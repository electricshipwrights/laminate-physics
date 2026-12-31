//! CLI binary for the validation scorecard (`bazel run //crates/lam-scorecard:scorecard -- <cmd>`).

use std::env;
use std::path::PathBuf;
use std::process;

use lam_scorecard::engine::{
    Config, RunOpts, cmd_check, cmd_diff, cmd_render, cmd_rescan, cmd_run, cmd_score, cmd_stale,
    format_list, scorecard_files,
};
use lam_scorecard::resolve_repo_root;
use lam_scorecard::suites::{ROLE_KINDS, VV_KINDS};

fn usage() -> ! {
    eprintln!(
        "Usage: scorecard [--repo <dir>] <command> [options]\n\n\
Commands:\n  \
  run      [--only IDS] [--tier fast|full] [--stale] [--fail-fast] [--runner python|rust|auto]\n  \
  all      [--only IDS] [--tier fast|full] [--stale] [--fail-fast] [--runner python|rust|auto]\n  \
  score    score recorded results into validation/scorecard.json\n  \
  render   render validation/SCORECARD.md from validation/scorecard.json\n  \
  check    verify registry, validation/scorecard.json, and validation/SCORECARD.md\n  \
  stale    [--strict] [--ids]\n  \
  diff     OLD [NEW] [--min-move F] [--min-v-move F] [--flips-only]\n  \
  list     [--vv KIND] [--role ROLE]\n  \
  files    list files comprising a refreshed scorecard\n  \
  rescan   re-read verdict lines from logs under validation/results/scorecard/logs/"
    );
    process::exit(2);
}

fn split_opt(arg: &str) -> (&str, Option<&str>) {
    if arg.starts_with("--")
        && let Some((k, v)) = arg.split_once('=')
    {
        return (k, Some(v));
    }
    (arg, None)
}

fn next_value<'a>(args: &'a [String], i: &mut usize, inline: Option<&'a str>) -> &'a str {
    if let Some(v) = inline {
        return v;
    }
    *i += 1;
    args.get(*i).map(String::as_str).unwrap_or_else(|| usage())
}

fn parse_nonneg_finite(raw: &str, flag: &str) -> f64 {
    match raw.parse::<f64>() {
        Ok(v) if v.is_finite() && v >= 0.0 => v,
        _ => {
            eprintln!("invalid {flag} `{raw}` (expected finite number >= 0)");
            process::exit(2);
        }
    }
}

fn parse_run_opts(args: &[String]) -> RunOpts {
    let mut opts = RunOpts {
        only: String::new(),
        tier: "full".to_string(),
        stale_only: false,
        fail_fast: false,
        runner: "python".to_string(),
    };
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_opt(&args[i]);
        match flag {
            "--only" => {
                opts.only = next_value(args, &mut i, inline).to_string();
            }
            "--tier" => {
                let t = next_value(args, &mut i, inline).to_string();
                if t != "fast" && t != "full" {
                    eprintln!("invalid --tier `{t}` (expected fast or full)");
                    process::exit(2);
                }
                opts.tier = t;
            }
            "--stale" if inline.is_none() => opts.stale_only = true,
            "--fail-fast" if inline.is_none() => opts.fail_fast = true,
            "--runner" => {
                let r = next_value(args, &mut i, inline).to_string();
                if !matches!(r.as_str(), "python" | "rust" | "auto") {
                    eprintln!("invalid --runner `{r}` (expected python, rust, or auto)");
                    process::exit(2);
                }
                opts.runner = r;
            }
            "-h" | "--help" if inline.is_none() => usage(),
            _ => {
                eprintln!("unknown option: {}", args[i]);
                usage();
            }
        }
        i += 1;
    }
    opts
}

fn main() {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let mut idx = 0;
    let mut explicit_repo: Option<PathBuf> = None;
    while idx < raw_args.len() {
        let (flag, inline) = split_opt(&raw_args[idx]);
        if flag == "--repo" {
            let p = next_value(&raw_args, &mut idx, inline);
            explicit_repo = Some(PathBuf::from(p));
            idx += 1;
        } else if (flag == "-h" || flag == "--help") && inline.is_none() {
            usage();
        } else {
            break;
        }
    }
    if idx >= raw_args.len() {
        usage();
    }
    let cmd = raw_args[idx].as_str();
    let rest = &raw_args[idx + 1..];

    let root = match resolve_repo_root(explicit_repo.as_deref()) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ERROR: {e}");
            process::exit(2);
        }
    };
    let cfg = Config::default_for(root);

    let code = match cmd {
        "score" => cmd_score(&cfg),
        "render" => cmd_render(&cfg),
        "check" => cmd_check(&cfg),
        "rescan" => cmd_rescan(&cfg),
        "files" => {
            for f in scorecard_files(&cfg) {
                println!("{f}");
            }
            0
        }
        "stale" => {
            let mut strict = false;
            let mut ids = false;
            for a in rest {
                match a.as_str() {
                    "--strict" => strict = true,
                    "--ids" => ids = true,
                    "-h" | "--help" => usage(),
                    other => {
                        eprintln!("unknown option: {other}");
                        usage();
                    }
                }
            }
            cmd_stale(&cfg, strict, ids)
        }
        "list" => {
            let mut vv = String::new();
            let mut role = String::new();
            let mut i = 0;
            while i < rest.len() {
                let (flag, inline) = split_opt(&rest[i]);
                match flag {
                    "--vv" => {
                        let v = next_value(rest, &mut i, inline).to_string();
                        if !VV_KINDS.contains(&v.as_str()) {
                            eprintln!("invalid --vv `{v}`");
                            process::exit(2);
                        }
                        vv = v;
                    }
                    "--role" => {
                        let r = next_value(rest, &mut i, inline).to_string();
                        if !ROLE_KINDS.contains(&r.as_str()) {
                            eprintln!("invalid --role `{r}`");
                            process::exit(2);
                        }
                        role = r;
                    }
                    "-h" | "--help" if inline.is_none() => usage(),
                    _ => {
                        eprintln!("unknown option: {}", rest[i]);
                        usage();
                    }
                }
                i += 1;
            }
            print!("{}", format_list(&cfg, &vv, &role));
            0
        }
        "diff" => {
            let mut pos = Vec::new();
            let mut min_move = 0.05_f64;
            let mut min_v_move = 0.005_f64;
            let mut flips_only = false;
            let mut i = 0;
            while i < rest.len() {
                let (flag, inline) = split_opt(&rest[i]);
                match flag {
                    "--min-move" => {
                        let raw = next_value(rest, &mut i, inline);
                        min_move = parse_nonneg_finite(raw, "--min-move");
                    }
                    "--min-v-move" => {
                        let raw = next_value(rest, &mut i, inline);
                        min_v_move = parse_nonneg_finite(raw, "--min-v-move");
                    }
                    "--flips-only" if inline.is_none() => flips_only = true,
                    "-h" | "--help" if inline.is_none() => usage(),
                    _ if rest[i].starts_with('-') => {
                        eprintln!("unknown option: {}", rest[i]);
                        usage();
                    }
                    _ => pos.push(rest[i].as_str()),
                }
                i += 1;
            }
            if pos.is_empty() || pos.len() > 2 {
                usage();
            }
            cmd_diff(
                &cfg,
                pos[0],
                pos.get(1).copied(),
                min_move,
                min_v_move,
                flips_only,
            )
        }
        "run" => {
            let opts = parse_run_opts(rest);
            cmd_run(&cfg, &opts)
        }
        "all" => {
            let opts = parse_run_opts(rest);
            let rc1 = cmd_run(&cfg, &opts);
            let rc2 = cmd_score(&cfg);
            let rc3 = cmd_render(&cfg);
            rc1.max(rc2).max(rc3)
        }
        other => {
            eprintln!("unknown command: {other}");
            usage();
        }
    };
    process::exit(code);
}
