//! Pack a deterministic, relocatable `lamx-dist.tar.gz` bundle.
//!
//! Archive layout:
//!   bin/lamx
//!   share/lamx/README.txt
//!   share/lamx/SKILL.md
//!   share/lamx/validation/...

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use lam_devtools::tar_util::{TarEntry, write_tar_gz};

const README_TEXT: &str = "\
Laminate Physics — Standalone `lamx` CLI Distribution
=====================================================

Layout:
  bin/lamx                 Self-contained native CLI binary (C99 + Apple Metal on macOS)
  share/lamx/SKILL.md      Embedded agent skill definition
  share/lamx/validation/   Empirical & analytical validation baselines for `lamx validate`

Quick install (unpack into ~/.local or any prefix on $PATH):
  tar -xzf lamx-dist.tar.gz -C ~/.local
  export PATH=\"$HOME/.local/bin:$PATH\"

Verify installation & active GPU/CPU backend:
  lamx doctor
  lamx list

Install the agent skill into ~/.agents/skills, ~/.claude/skills, or ~/.gemini/config/skills:
  lamx skill --install --target agents
";

fn validation_arcname(path_str: &str) -> String {
    let norm = path_str.replace('\\', "/");
    let rel = if let Some((_, after)) = norm.split_once("/validation/") {
        after
    } else if let Some(after) = norm.strip_prefix("validation/") {
        after
    } else {
        norm.rsplit('/').next().unwrap_or(&norm)
    };
    format!("share/lamx/validation/{rel}")
}

fn run() -> Result<(), String> {
    let mut lamx_bin: Option<PathBuf> = None;
    let mut skill_md: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut validation_files: Vec<String> = Vec::new();

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--lamx-bin" => {
                lamx_bin = Some(PathBuf::from(args.next().ok_or("missing --lamx-bin")?))
            }
            "--skill-md" => {
                skill_md = Some(PathBuf::from(args.next().ok_or("missing --skill-md")?))
            }
            "--out" => out_path = Some(PathBuf::from(args.next().ok_or("missing --out")?)),
            other if !other.starts_with('-') => validation_files.push(other.to_string()),
            other => return Err(format!("unknown argument `{other}`")),
        }
    }

    let lamx_bin = lamx_bin.ok_or("missing required --lamx-bin")?;
    let skill_md = skill_md.ok_or("missing required --skill-md")?;
    let out_path = out_path.ok_or("missing required --out")?;

    let mut entries: Vec<TarEntry> = vec![
        TarEntry {
            path: "bin/lamx".to_string(),
            mode: 0o755,
            data: fs::read(&lamx_bin).map_err(|e| format!("read {}: {e}", lamx_bin.display()))?,
        },
        TarEntry {
            path: "share/lamx/SKILL.md".to_string(),
            mode: 0o644,
            data: fs::read(&skill_md).map_err(|e| format!("read {}: {e}", skill_md.display()))?,
        },
    ];
    let mut seen: BTreeSet<String> = entries.iter().map(|e| e.path.clone()).collect();

    validation_files.sort();
    for vf in validation_files {
        let p = Path::new(&vf);
        if !p.is_file() {
            return Err(format!("Missing validation input file: {vf}"));
        }
        let arc = validation_arcname(&vf);
        if !seen.insert(arc.clone()) {
            continue;
        }
        entries.push(TarEntry {
            path: arc,
            mode: 0o644,
            data: fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))?,
        });
    }

    if !seen.contains("share/lamx/validation/baselines.json") {
        return Err(
            "Validation inputs must include validation/baselines.json for standalone `lamx validate`"
                .to_string(),
        );
    }

    entries.sort_by(|a, b| a.path.cmp(&b.path));
    entries.push(TarEntry {
        path: "share/lamx/README.txt".to_string(),
        mode: 0o644,
        data: README_TEXT.as_bytes().to_vec(),
    });

    write_tar_gz(&out_path, &entries)
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("pack_dist error: {e}");
            ExitCode::FAILURE
        }
    }
}
