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
        match args[i].as_str() {
            "--only" => {
                i += 1;
                opts.only = args.get(i).cloned().unwrap_or_else(|| usage());
            }
            "--tier" => {
                i += 1;
                let t = args.get(i).cloned().unwrap_or_else(|| usage());
                if t != "fast" && t != "full" {
                    eprintln!("invalid --tier `{t}` (expected fast or full)");
                    process::exit(2);
                }
                opts.tier = t;
            }
            "--stale" => opts.stale_only = true,
            "--fail-fast" => opts.fail_fast = true,
            "--runner" => {
                i += 1;
                let r = args.get(i).cloned().unwrap_or_else(|| usage());
                if !matches!(r.as_str(), "python" | "rust" | "auto") {
                    eprintln!("invalid --runner `{r}` (expected python, rust, or auto)");
                    process::exit(2);
                }
                opts.runner = r;
            }
            other => {
                eprintln!("unknown option: {other}");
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
        if raw_args[idx] == "--repo" {
            idx += 1;
            let p = raw_args.get(idx).unwrap_or_else(|| usage());
            explicit_repo = Some(PathBuf::from(p));
            idx += 1;
        } else if raw_args[idx] == "-h" || raw_args[idx] == "--help" {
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
                match rest[i].as_str() {
                    "--vv" => {
                        i += 1;
                        let v = rest.get(i).cloned().unwrap_or_else(|| usage());
                        if !VV_KINDS.contains(&v.as_str()) {
                            eprintln!("invalid --vv `{v}`");
                            process::exit(2);
                        }
                        vv = v;
                    }
                    "--role" => {
                        i += 1;
                        let r = rest.get(i).cloned().unwrap_or_else(|| usage());
                        if !ROLE_KINDS.contains(&r.as_str()) {
                            eprintln!("invalid --role `{r}`");
                            process::exit(2);
                        }
                        role = r;
                    }
                    other => {
                        eprintln!("unknown option: {other}");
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
                match rest[i].as_str() {
                    "--min-move" => {
                        i += 1;
                        min_move = rest.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
                    }
                    "--min-v-move" => {
                        i += 1;
                        min_v_move = rest.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
                    }
                    "--flips-only" => flips_only = true,
                    other if other.starts_with('-') => {
                        eprintln!("unknown option: {other}");
                        usage();
                    }
                    other => pos.push(other),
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
