use std::env;
use std::path::PathBuf;
use std::process;

use clap::{Parser, Subcommand};
use lam_docs::{check_out_dir_sync, compile_wiki, find_repo_root, write_wiki};

#[derive(Parser)]
#[command(
    name = "lam-docs",
    about = "Build and validate the Wikipedia-style Laminate Physics documentation wiki"
)]
struct Cli {
    /// Repository root directory (defaults to BUILD_WORKSPACE_DIRECTORY or walking up from cwd)
    #[arg(long)]
    root: Option<PathBuf>,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Compile wiki/*.md into docs/*.html
    Build {
        #[arg(long, default_value = "wiki")]
        src: String,
        #[arg(long, default_value = "docs")]
        out: String,
        /// Fail if broken wikilinks, unknown macros, or orphan pages exist
        #[arg(long)]
        strict: bool,
    },
    /// Verify links, macros, orphans, and check that docs/ matches wiki/*.md
    Check {
        #[arg(long, default_value = "wiki")]
        src: String,
        #[arg(long, default_value = "docs")]
        out: String,
        /// Skip comparing generated files against docs/ on disk
        #[arg(long)]
        skip_disk_sync: bool,
    },
}

fn resolve_root(arg: Option<PathBuf>) -> Result<PathBuf, String> {
    if let Some(p) = arg {
        return Ok(p);
    }
    if let Ok(ws) = env::var("BUILD_WORKSPACE_DIRECTORY") {
        if !ws.is_empty() {
            return Ok(PathBuf::from(ws));
        }
    }
    let cwd = env::current_dir().map_err(|e| format!("cwd: {e}"))?;
    find_repo_root(&cwd)
}

fn main() {
    let cli = Cli::parse();
    let root = match resolve_root(cli.root) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(1);
        }
    };

    match cli.cmd {
        Cmd::Build { src, out, strict } => {
            let wiki_dir = root.join(src);
            let out_dir = root.join(out);
            match write_wiki(&root, &wiki_dir, &out_dir) {
                Ok(report) => {
                    println!(
                        "Built {} wiki articles ({} files written to {}).",
                        report.article_count,
                        report.written_files.len(),
                        out_dir.display()
                    );
                    report_issues(&report.broken_links, &report.unresolved_macros, &report.orphan_slugs);
                    if strict
                        && (!report.broken_links.is_empty()
                            || !report.unresolved_macros.is_empty()
                            || !report.orphan_slugs.is_empty())
                    {
                        process::exit(1);
                    }
                }
                Err(e) => {
                    eprintln!("build failed: {e}");
                    process::exit(1);
                }
            }
        }
        Cmd::Check {
            src,
            out,
            skip_disk_sync,
        } => {
            let wiki_dir = root.join(src);
            let out_dir = root.join(out);
            match compile_wiki(&root, &wiki_dir) {
                Ok((site, report)) => {
                    report_issues(&report.broken_links, &report.unresolved_macros, &report.orphan_slugs);
                    let diffs = if skip_disk_sync {
                        Vec::new()
                    } else {
                        check_out_dir_sync(&site, &out_dir)
                    };
                    for d in &diffs {
                        eprintln!("stale: {d}");
                    }
                    if !report.broken_links.is_empty()
                        || !report.unresolved_macros.is_empty()
                        || !report.orphan_slugs.is_empty()
                        || !diffs.is_empty()
                    {
                        process::exit(1);
                    }
                    println!(
                        "Wiki check passed ({} articles, 0 broken links, 0 orphans).",
                        report.article_count
                    );
                }
                Err(e) => {
                    eprintln!("check failed: {e}");
                    process::exit(1);
                }
            }
        }
    }
}

fn report_issues(broken: &[String], macros: &[String], orphans: &[String]) {
    for b in broken {
        eprintln!("broken link: {b}");
    }
    for m in macros {
        eprintln!("unresolved macro: {m}");
    }
    for o in orphans {
        eprintln!("orphan page (no incoming wikilinks): {o}");
    }
}
