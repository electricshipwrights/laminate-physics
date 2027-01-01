//! Bake and verify format-v2 two-level SDF bricks for the 13 reference validation hulls.
//!
//! Native Rust replacement for `scripts/bake_reference_bricks.py`.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use lam_sdf::reference_bricks::{
    BrickCheckGates, COARSE_FACTOR, REFERENCE_HULL_NAMES, bake_offset_hull_two_level,
    build_reference_hull, check_brick, write_reference_brick_bundle,
};

fn resolve_default_root() -> PathBuf {
    if let Some(ws) = env::var_os("BUILD_WORKSPACE_DIRECTORY") {
        return PathBuf::from(ws);
    }
    env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn resolve_cli_path(raw: &str) -> PathBuf {
    let p = PathBuf::from(raw);
    if p.is_absolute() {
        return p;
    }
    if let Some(wd) = env::var_os("BUILD_WORKING_DIRECTORY") {
        return PathBuf::from(wd).join(p);
    }
    p
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let root = resolve_default_root();
    let mut only: Option<String> = None;
    let mut out_dir = root.join("validation").join("bricks");
    let mut lit_dir = root.join("validation").join("literature");
    let mut spacing_scale = 1.0_f64;
    let mut coarse_factor = COARSE_FACTOR;
    let mut check_only = false;
    let mut no_check = false;

    let mut i = 0usize;
    let next_val = |flag: &str, inline: Option<&str>, idx: &mut usize, args: &[String]| -> Result<String, ExitCode> {
        if let Some(v) = inline {
            return Ok(v.to_string());
        }
        *idx += 1;
        args.get(*idx).cloned().ok_or_else(|| {
            eprintln!("missing value for {flag}");
            ExitCode::from(2)
        })
    };
    while i < args.len() {
        let arg = args[i].as_str();
        let (flag, inline) = match arg.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (arg, None),
        };
        match flag {
            "--only" => match next_val("--only", inline, &mut i, &args) {
                Ok(v) => only = Some(v),
                Err(code) => return code,
            },
            "--out" => match next_val("--out", inline, &mut i, &args) {
                Ok(v) => out_dir = resolve_cli_path(&v),
                Err(code) => return code,
            },
            "--lit-dir" => match next_val("--lit-dir", inline, &mut i, &args) {
                Ok(v) => lit_dir = resolve_cli_path(&v),
                Err(code) => return code,
            },
            "--spacing-scale" => match next_val("--spacing-scale", inline, &mut i, &args) {
                Ok(v) => match v.parse::<f64>() {
                    Ok(s) if s.is_finite() && s > 0.0 => spacing_scale = s,
                    _ => {
                        eprintln!("invalid --spacing-scale (must be finite and > 0): {v}");
                        return ExitCode::from(2);
                    }
                },
                Err(code) => return code,
            },
            "--coarse-factor" => match next_val("--coarse-factor", inline, &mut i, &args) {
                Ok(v) => match v.parse::<usize>() {
                    Ok(k) if k >= 1 => coarse_factor = k,
                    _ => {
                        eprintln!("invalid --coarse-factor (must be integer >= 1): {v}");
                        return ExitCode::from(2);
                    }
                },
                Err(code) => return code,
            },
            "--check-only" if inline.is_none() => check_only = true,
            "--no-check" if inline.is_none() => no_check = true,
            "-h" | "--help" if inline.is_none() => {
                println!(
                    "Usage: bake_reference_bricks [--only h1,h2] [--out DIR] [--lit-dir DIR] \
                     [--spacing-scale S] [--coarse-factor K] [--check-only] [--no-check]\n\
                     Hulls: {}",
                    REFERENCE_HULL_NAMES.join(", ")
                );
                return ExitCode::SUCCESS;
            }
            _ => {
                eprintln!("unknown argument: {arg}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let names: Vec<String> = match only {
        None => REFERENCE_HULL_NAMES.iter().map(|s| (*s).to_string()).collect(),
        Some(raw) => {
            let parsed: Vec<String> = raw
                .split(',')
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .collect();
            if parsed.is_empty() {
                eprintln!(
                    "--only must name at least one hull; choose from {}",
                    REFERENCE_HULL_NAMES.join(", ")
                );
                return ExitCode::from(2);
            }
            parsed
        }
    };
    let unknown: Vec<&str> = names
        .iter()
        .map(String::as_str)
        .filter(|n| !REFERENCE_HULL_NAMES.contains(n))
        .collect();
    if !unknown.is_empty() {
        eprintln!(
            "unknown hull(s): {}; choose from {}",
            unknown.join(", "),
            REFERENCE_HULL_NAMES.join(", ")
        );
        return ExitCode::from(2);
    }

    let mut all_ok = true;
    for name in &names {
        let def = match build_reference_hull(name, &lit_dir) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[{name}] build failed: {e}");
                return ExitCode::FAILURE;
            }
        };
        let h = def.default_h * spacing_scale;
        let base = out_dir.join(name);
        if !check_only {
            let baked = match bake_offset_hull_two_level(&def.hull, h, coarse_factor, 8) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("[{name}] bake failed: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if let Err(e) = write_reference_brick_bundle(&baked, &base, def.info_json.clone()) {
                eprintln!("[{name}] write failed: {e}");
                return ExitCode::FAILURE;
            }
            let base_s = base.to_string_lossy();
            let total_bytes: u64 = [".json", ".blocks.bin", ".pool.bin", ".coarse.bin"]
                .iter()
                .filter_map(|ext| fs::metadata(format!("{base_s}{ext}")).ok())
                .map(|m| m.len())
                .sum();
            let m = &baked.brick.meta;
            let total_blks = m.block_dims[0] * m.block_dims[1] * m.block_dims[2];
            println!(
                "[{name}] h = {:.1} mm  fine {:?}  coarse {:?}  blocks {}/{}  {:.1} MB  ({:.1} s)",
                h * 1000.0,
                m.dims,
                m.coarse.dims,
                m.active_blocks,
                total_blks,
                (total_bytes as f64) / 1.0e6,
                baked.bake_ms / 1000.0,
            );
        }
        if !no_check {
            let res = match check_brick(&def.hull, def.volume_ref_m3, &base, 20000, 0, BrickCheckGates::default()) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("[{name}] check failed: {e}");
                    return ExitCode::FAILURE;
                }
            };
            all_ok &= res.ok;
            let vr = res
                .volume_table_vs_ref_rel
                .map(|v| format!("  table vs ref {:+.2}%", v * 100.0))
                .unwrap_or_default();
            println!(
                "[{name}] {}  band misses {}/{}  sign errors {}  band |err|/h p50 {:.3} p99 {:.3} max {:.3}  \
                 far rel max out {:.2}% in {:.2}%  vol brick vs table {:+.2}%{vr}",
                if res.ok { "PASS" } else { "FAIL" },
                res.in_band_not_in_stored_block,
                res.in_band_points,
                res.sign_wrong_beyond_h,
                res.in_band_abs_err_p50_over_h,
                res.in_band_abs_err_p99_over_h,
                res.in_band_abs_err_max_over_h,
                res.outside_beyond_band_rel_err_max * 100.0,
                res.inside_beyond_band_rel_err_max * 100.0,
                res.volume_brick_vs_table_rel * 100.0,
            );
            if !res.failures.is_empty() {
                eprintln!("[{name}]   GATE FAILURES: {}", res.failures.join(", "));
            }
        }
    }
    if all_ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
