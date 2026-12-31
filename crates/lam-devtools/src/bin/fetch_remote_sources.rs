//! CLI binary replacing `scripts/fetch_remote_sources.py`.

use std::env;
use std::path::PathBuf;
use std::process;

use lam_devtools::fetch_remote_sources::{
    default_cache_dir, download_verified, load_manifest, safe_resolve_under, verify_repo_archives,
};
use lam_devtools::{resolve_cli_path, resolve_repo_root};

fn usage(code: i32) -> ! {
    eprintln!(
        "Usage: fetch_remote_sources [options]\n\n\
Options:\n  \
  --list                List all registered upstream datasets\n  \
  --dataset <id>        Dataset ID(s) to fetch (repeatable)\n  \
  --all-repo            Fetch all archive_in_repo datasets into validation/sources/\n  \
  --verify-repo         Verify all archive_in_repo datasets on disk\n  \
  --include-docs        Also download external_docs (into --dest)\n  \
  --to-repo             Write archive_in_repo datasets into their repo_dir\n  \
  --dest <dir>          Destination root for external archives\n  \
  --force               Overwrite existing mismatched files\n  \
  --continue-on-error   Continue remaining datasets if one fails\n  \
  --repo <dir>          Override repository root"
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
    let mut list_only = false;
    let mut datasets_req: Vec<String> = Vec::new();
    let mut all_repo = false;
    let mut verify_repo = false;
    let mut include_docs = false;
    let mut to_repo = false;
    let mut dest = default_cache_dir();
    let mut force = false;
    let mut continue_on_error = false;
    let mut explicit_repo: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_opt(&args[i]);
        match flag {
            "-h" | "--help" if inline.is_none() => usage(0),
            "--list" if inline.is_none() => list_only = true,
            "--all-repo" if inline.is_none() => all_repo = true,
            "--verify-repo" if inline.is_none() => verify_repo = true,
            "--include-docs" if inline.is_none() => include_docs = true,
            "--to-repo" if inline.is_none() => to_repo = true,
            "--force" if inline.is_none() => force = true,
            "--continue-on-error" if inline.is_none() => continue_on_error = true,
            "--dataset" => {
                let v = if let Some(val) = inline {
                    val.to_string()
                } else {
                    i += 1;
                    args.get(i).cloned().unwrap_or_else(|| usage(2))
                };
                datasets_req.push(v);
            }
            "--dest" => {
                let v = if let Some(val) = inline {
                    val
                } else {
                    i += 1;
                    args.get(i).map(String::as_str).unwrap_or_else(|| usage(2))
                };
                dest = resolve_cli_path(v);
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

    let root = match resolve_repo_root(explicit_repo.as_deref()) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ERROR: {e}");
            process::exit(2);
        }
    };

    if verify_repo {
        match verify_repo_archives(&root) {
            Ok(rows) => {
                let mut failures = 0;
                for (label, ok, msg) in rows {
                    let status = if ok { "PASS" } else { "FAIL" };
                    println!("[{status}] {label}: {msg}");
                    if !ok {
                        failures += 1;
                    }
                }
                process::exit(if failures > 0 { 1 } else { 0 });
            }
            Err(e) => {
                eprintln!("ERROR: {e}");
                process::exit(1);
            }
        }
    }

    let manifest = match load_manifest(&root) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("ERROR: {e}");
            process::exit(2);
        }
    };
    let Some(datasets) = manifest.get("datasets").and_then(|v| v.as_object()) else {
        eprintln!("ERROR: remote_sources.json missing `datasets` object");
        process::exit(2);
    };

    if list_only {
        for (ds_id, ds) in datasets {
            let tot: u64 = ds
                .get("files")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|f| f.get("size").and_then(|v| v.as_u64()))
                        .sum()
                })
                .unwrap_or(0);
            let loc = if ds.get("archive_in_repo").and_then(|v| v.as_bool()).unwrap_or(false) {
                ds.get("repo_dir").and_then(|v| v.as_str()).unwrap_or("external")
            } else {
                "external"
            };
            let lic = ds.get("license").and_then(|v| v.as_str()).unwrap_or("");
            let title = ds.get("title").and_then(|v| v.as_str()).unwrap_or("");
            println!(
                "{:<26}  {:9.2} MB  {:<14}  [{loc}]  {title}",
                ds_id,
                (tot as f64) / 1e6,
                lic
            );
        }
        process::exit(0);
    }

    let mut targets = datasets_req;
    if all_repo {
        for (k, v) in datasets {
            if v.get("archive_in_repo").and_then(|b| b.as_bool()).unwrap_or(false)
                && !targets.contains(k)
            {
                targets.push(k.clone());
            }
        }
    }
    if targets.is_empty() {
        eprintln!("ERROR: Specify --list, --verify-repo, --all-repo, or --dataset <id>");
        usage(2);
    }

    let mut failures = 0;
    for ds_id in &targets {
        let Some(ds) = datasets.get(ds_id) else {
            eprintln!("Unknown dataset: {ds_id}");
            process::exit(2);
        };
        let title = ds.get("title").and_then(|v| v.as_str()).unwrap_or("");
        let lic = ds.get("license").and_then(|v| v.as_str()).unwrap_or("");
        println!("=== {ds_id}: {title} ({lic}) ===");
        let base_dir = if (to_repo || all_repo)
            && ds.get("archive_in_repo").and_then(|b| b.as_bool()).unwrap_or(false)
        {
            let repo_dir = ds.get("repo_dir").and_then(|v| v.as_str()).unwrap_or("");
            match safe_resolve_under(&root, &[repo_dir]) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("  [ERROR]  {ds_id}: {e}");
                    if !continue_on_error {
                        process::exit(1);
                    }
                    failures += 1;
                    continue;
                }
            }
        } else {
            match safe_resolve_under(&dest, &[ds_id]) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("  [ERROR]  {ds_id}: {e}");
                    if !continue_on_error {
                        process::exit(1);
                    }
                    failures += 1;
                    continue;
                }
            }
        };

        if let Some(files) = ds.get("files").and_then(|v| v.as_array()) {
            for f in files {
                let fname = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let res = safe_resolve_under(&base_dir, &[fname])
                    .and_then(|dest_file| download_verified(f, &dest_file, force));
                if let Err(e) = res {
                    failures += 1;
                    eprintln!("  [ERROR]  {ds_id}/{fname}: {e}");
                    if !continue_on_error {
                        process::exit(1);
                    }
                }
            }
        }
        if include_docs && let Some(docs) = ds.get("external_docs").and_then(|v| v.as_array()) {
            let doc_dir = match safe_resolve_under(&dest, &[ds_id]) {
                Ok(p) => p,
                Err(e) => {
                    failures += 1;
                    eprintln!("  [ERROR]  {ds_id} external_docs: {e}");
                    if !continue_on_error {
                        process::exit(1);
                    }
                    continue;
                }
            };
            for f in docs {
                let fname = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let res = safe_resolve_under(&doc_dir, &[fname])
                    .and_then(|dest_file| download_verified(f, &dest_file, force));
                if let Err(e) = res {
                    failures += 1;
                    eprintln!("  [ERROR]  {ds_id}/{fname}: {e}");
                    if !continue_on_error {
                        process::exit(1);
                    }
                }
            }
        }
    }
    process::exit(if failures > 0 { 1 } else { 0 });
}
