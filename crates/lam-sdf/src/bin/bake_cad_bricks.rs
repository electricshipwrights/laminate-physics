//! Bake and verify format-v2 two-level SDF bricks for the 11 CAD / direct-mesh benchmark hulls.
//!
//! Native pure-Rust replacement for `scripts/bake_cad_bricks.py` (no Python, no OpenCASCADE `DRAWEXE`).

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use lam_sdf::cad_bricks::{CAD_HULL_NAMES, bake_and_check_cad_hull, cad_hull_spec};
use lam_sdf::reference_bricks::COARSE_FACTOR;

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
    let mut sources_dir = root.join("validation").join("sources");
    let mut cad_override: Option<PathBuf> = None;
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
            "--sources-dir" => match next_val("--sources-dir", inline, &mut i, &args) {
                Ok(v) => sources_dir = resolve_cli_path(&v),
                Err(code) => return code,
            },
            "--cad" => match next_val("--cad", inline, &mut i, &args) {
                Ok(v) => cad_override = Some(resolve_cli_path(&v)),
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
                    "Usage: bake_cad_bricks [--only h1,h2] [--out DIR] [--sources-dir DIR] \
                     [--cad FILE] [--spacing-scale S] [--coarse-factor K] [--check-only] [--no-check]\n\
                     Hulls: {}",
                    CAD_HULL_NAMES.join(", ")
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
        None => CAD_HULL_NAMES.iter().map(|s| (*s).to_string()).collect(),
        Some(raw) => {
            let parsed: Vec<String> = raw
                .split(',')
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .collect();
            if parsed.is_empty() {
                eprintln!(
                    "--only must name at least one hull; choose from {}",
                    CAD_HULL_NAMES.join(", ")
                );
                return ExitCode::from(2);
            }
            parsed
        }
    };
    let unknown: Vec<&str> = names
        .iter()
        .map(String::as_str)
        .filter(|n| !CAD_HULL_NAMES.contains(n))
        .collect();
    if !unknown.is_empty() {
        eprintln!(
            "unknown hull(s): {}; choose from {}",
            unknown.join(", "),
            CAD_HULL_NAMES.join(", ")
        );
        return ExitCode::from(2);
    }
    if cad_override.is_some() && names.len() != 1 {
        eprintln!("--cad needs exactly one hull in --only");
        return ExitCode::from(2);
    }
    if check_only && no_check {
        eprintln!("--check-only and --no-check cannot be used together");
        return ExitCode::from(2);
    }

    let mut all_ok = true;
    for name in &names {
        let spec = cad_hull_spec(name).unwrap();
        let t0 = Instant::now();
        let res = match bake_and_check_cad_hull(
            &spec,
            &sources_dir,
            &out_dir,
            cad_override.as_deref(),
            spacing_scale,
            coarse_factor,
            check_only,
            no_check,
            20_000,
        ) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[{name}] failed: {e}");
                return ExitCode::FAILURE;
            }
        };
        if let Some(ref topo) = res.topology {
            println!(
                "[{name}] direct 3D mesh {} triangles -> {} stbd triangles \
                 (watertight={}, open_edges={}, submerged_open={}, bad_wind={}, signed_vol={:.5} m^3), {:.1} s",
                res.cad_triangles,
                res.hull_triangles,
                spec.watertight,
                topo.open_edges,
                topo.submerged_open_edges,
                topo.inconsistent_winding_edges,
                topo.signed_volume_m3,
                t0.elapsed().as_secs_f64(),
            );
        } else if let Some((ns, nl)) = res.table_dims {
            println!(
                "[{name}] CAD {} triangles -> table {ns} x {nl} ({} hole nodes filled), {:.1} s",
                res.cad_triangles,
                res.holes_filled,
                t0.elapsed().as_secs_f64(),
            );
        }
        if let Some(ref baked) = res.baked {
            let base = out_dir.join(name);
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
                res.h * 1000.0,
                m.dims,
                m.coarse.dims,
                m.active_blocks,
                total_blks,
                (total_bytes as f64) / 1.0e6,
                baked.bake_ms / 1000.0,
            );
        }
        if let Some(ref chk) = res.check {
            all_ok &= res.ok;
            let vr = chk
                .volume_table_vs_ref_rel
                .map(|v| format!("  table vs ref {:+.2}%", v * 100.0))
                .unwrap_or_default();
            println!(
                "[{name}] {}  band misses {}/{}  sign errors {}  band |err|/h p50 {:.3} p99 {:.3} max {:.3}  \
                 far rel max out {:.2}% in {:.2}%  vol brick vs table {:+.2}%{vr}",
                if res.ok { "PASS" } else { "FAIL" },
                chk.in_band_not_in_stored_block,
                chk.in_band_points,
                chk.sign_wrong_beyond_h,
                chk.in_band_abs_err_p50_over_h,
                chk.in_band_abs_err_p99_over_h,
                chk.in_band_abs_err_max_over_h,
                chk.outside_beyond_band_rel_err_max * 100.0,
                chk.inside_beyond_band_rel_err_max * 100.0,
                chk.volume_brick_vs_table_rel * 100.0,
            );
            if !chk.failures.is_empty() {
                eprintln!("[{name}]   GATE FAILURES: {}", chk.failures.join(", "));
            }
        }
        if let Some(ref fid) = res.fidelity {
            println!(
                "[{name}] CAD vertices -> table surface |d|/h: p50 {:.3} p99 {:.3} max {:.3} (> h/2: {:.2}% of {})",
                fid.cad_dist_p50_over_h,
                fid.cad_dist_p99_over_h,
                fid.cad_dist_max_over_h,
                fid.cad_frac_beyond_half_h * 100.0,
                fid.cad_vertices,
            );
            if !(fid.cad_dist_p99_over_h <= 0.5) {
                eprintln!(
                    "[{name}]   GATE FAILURES: cad_dist_p99_over_h={:.4} > 0.5",
                    fid.cad_dist_p99_over_h
                );
            }
        }
    }
    if all_ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
