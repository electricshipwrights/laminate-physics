//! Pack a laminate-physics CFD snapshot directory (`sequence.json` + `step_*.wave.{json,bin}`)
//! into a single-fetch `laminate_6dof_trace_v1` bundle (`<out>.6dof.json` + `<out>.waves.bin`)
//! for fast browser playback in the WebGL2 SDF raymarcher.
//!
//! Native Rust replacement for `web/sdf-raymarch/tools/pack_trace.py`.

use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;

use lam_devtools::resolve_cli_path;
use serde_json::{Map, Value, json};

fn euler_zyx_to_quat(roll: f64, pitch: f64, yaw: f64) -> [f64; 4] {
    let (sr, cr) = (0.5 * roll).sin_cos();
    let (sp, cp) = (0.5 * pitch).sin_cos();
    let (sy, cy) = (0.5 * yaw).sin_cos();
    [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]
}

fn parse_vec3_field(
    obj: &Map<String, Value>,
    key: &str,
    default: [f64; 3],
    frame_idx: usize,
) -> Result<[f64; 3], String> {
    let Some(val) = obj.get(key) else {
        return Ok(default);
    };
    if val.is_null() {
        return Ok(default);
    }
    let arr = val
        .as_array()
        .ok_or_else(|| format!("frame[{frame_idx}].{key} must be a 3-element array"))?;
    if arr.len() != 3 {
        return Err(format!(
            "frame[{frame_idx}].{key} must have 3 elements, got {}",
            arr.len()
        ));
    }
    let mut out = [0.0; 3];
    for i in 0..3 {
        let v = arr[i]
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("frame[{frame_idx}].{key}[{i}] must be a finite number"))?;
        out[i] = v;
    }
    Ok(out)
}

fn resolve_safe_child(base_dir: &Path, rel_str: &str, label: &str) -> Result<PathBuf, String> {
    if rel_str.trim().is_empty() {
        return Err(format!("{label} path must not be empty"));
    }
    let rel = Path::new(rel_str);
    if rel.is_absolute() {
        return Err(format!("{label} `{rel_str}` must be a relative path"));
    }
    let mut cur = base_dir.to_path_buf();
    let mut has_normal = false;
    for comp in rel.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => {
                has_normal = true;
                cur.push(seg);
                let meta = fs::symlink_metadata(&cur)
                    .map_err(|e| format!("stat {}: {e}", cur.display()))?;
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "{label} `{rel_str}` must not traverse symlinks ({})",
                        cur.display()
                    ));
                }
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "{label} `{rel_str}` must stay inside {}",
                    base_dir.display()
                ));
            }
        }
    }
    if !has_normal {
        return Err(format!("{label} `{rel_str}` must refer to a file"));
    }
    Ok(cur)
}

fn run() -> Result<(), String> {
    let mut snaps_dir: Option<String> = None;
    let mut out_base: Option<String> = None;
    let mut brick_ref: Option<String> = None;
    let mut name: Option<String> = None;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-o" | "--out" => out_base = Some(args.next().ok_or("missing value for --out")?),
            "--brick" => brick_ref = Some(args.next().ok_or("missing value for --brick")?),
            "--name" => name = Some(args.next().ok_or("missing value for --name")?),
            other if !other.starts_with('-') && snaps_dir.is_none() => {
                snaps_dir = Some(other.to_string())
            }
            other => return Err(format!("unknown argument `{other}`")),
        }
    }

    let snaps_dir = resolve_cli_path(&snaps_dir.ok_or("missing positional <snaps_dir>")?);
    let abs_out = resolve_cli_path(&out_base.ok_or("missing required -o/--out <out_base>")?);

    let manifest_path = snaps_dir.join("sequence.json");
    if !manifest_path.is_file() {
        return Err(format!("sequence.json not found in {}", snaps_dir.display()));
    }
    let manifest_raw = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("read {}: {e}", manifest_path.display()))?;
    let manifest: Value = serde_json::from_str(&manifest_raw)
        .map_err(|e| format!("parse {}: {e}", manifest_path.display()))?;
    let src_frames = manifest
        .get("frames")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{} missing `frames` array", manifest_path.display()))?;
    if src_frames.is_empty() {
        return Err(format!("{} contains zero frames", manifest_path.display()));
    }

    let out_dir = abs_out
        .parent()
        .ok_or_else(|| format!("invalid output path {}", abs_out.display()))?;
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let stem = abs_out
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("invalid output basename {}", abs_out.display()))?;
    let waves_bin_name = format!("{stem}.waves.bin");
    let waves_bin_path = out_dir.join(&waves_bin_name);
    let json_out_path = out_dir.join(format!("{stem}.6dof.json"));

    struct WaveMeta {
        nx: usize,
        ny: usize,
        origin: [f64; 2],
        spacing: [f64; 2],
        sym_y: bool,
    }
    let mut wave_meta: Option<WaveMeta> = None;
    let mut global_max_abs = 0.0_f64;
    let mut packed_chunks: Vec<Vec<u8>> = Vec::new();
    let mut out_frames: Vec<Value> = Vec::with_capacity(src_frames.len());
    let mut wave_presence: Vec<bool> = Vec::with_capacity(src_frames.len());
    let mut default_pivot = [0.0_f64; 3];
    let mut default_demi = 0.0_f64;

    for (idx, fr_val) in src_frames.iter().enumerate() {
        let fr = fr_val
            .as_object()
            .ok_or_else(|| format!("frame[{idx}] is not a JSON object"))?;
        let cg = parse_vec3_field(fr, "cg", [0.0; 3], idx)?;
        let pivot = parse_vec3_field(fr, "pivot", [0.0; 3], idx)?;
        let demi = fr
            .get("demihull_offset")
            .and_then(|v| v.as_f64())
            .or_else(|| fr.get("demihullOffset").and_then(|v| v.as_f64()))
            .unwrap_or(0.0);
        if idx == 0 {
            default_pivot = pivot;
            default_demi = demi;
        }

        let quat = if let Some(q_arr) = fr.get("quat").and_then(|v| v.as_array())
            && q_arr.len() == 4
            && let (Some(w), Some(x), Some(y), Some(z)) = (
                q_arr[0].as_f64(),
                q_arr[1].as_f64(),
                q_arr[2].as_f64(),
                q_arr[3].as_f64(),
            ) {
            [w, x, y, z]
        } else if let Some(rpy) = fr.get("rpy_rad").and_then(|v| v.as_array())
            && rpy.len() == 3
            && let (Some(r), Some(p), Some(y)) = (rpy[0].as_f64(), rpy[1].as_f64(), rpy[2].as_f64())
        {
            euler_zyx_to_quat(r, p, y)
        } else {
            let roll = fr.get("roll_rad").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let pitch = fr.get("pitch_rad").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let yaw = fr.get("yaw_rad").and_then(|v| v.as_f64()).unwrap_or(0.0);
            euler_zyx_to_quat(roll, pitch, yaw)
        };

        let step = fr.get("step").and_then(|v| v.as_i64()).unwrap_or(idx as i64);
        let t_s = fr
            .get("t_s")
            .and_then(|v| v.as_f64())
            .unwrap_or((idx as f64) * 0.1);
        let z_ref = fr.get("z_ref").and_then(|v| v.as_f64()).unwrap_or(0.0);

        let mut entry = Map::new();
        entry.insert("step".to_string(), json!(step));
        entry.insert("t_s".to_string(), json!(t_s));
        entry.insert("z_ref".to_string(), json!(z_ref));
        entry.insert("cg".to_string(), json!(cg));
        entry.insert("pivot".to_string(), json!(pivot));
        entry.insert("quat".to_string(), json!(quat));
        entry.insert("demihull_offset".to_string(), json!(demi));
        for opt_k in ["fx_n", "fy_n", "fz_n", "mx_nm", "my_nm", "mz_nm", "max_co"] {
            if let Some(v) = fr.get(opt_k).and_then(|v| v.as_f64()) {
                entry.insert(opt_k.to_string(), json!(v));
            }
        }

        let wave_rel = fr
            .get("wave_json")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty());
        wave_presence.push(wave_rel.is_some());

        if let Some(rel) = wave_rel {
            let w_json_path = resolve_safe_child(&snaps_dir, rel, "wave_json")?;
            let w_raw = fs::read_to_string(&w_json_path)
                .map_err(|e| format!("read {}: {e}", w_json_path.display()))?;
            let wmeta: Value = serde_json::from_str(&w_raw)
                .map_err(|e| format!("parse {}: {e}", w_json_path.display()))?;
            let eta_file = wmeta["eta_file"]
                .as_str()
                .ok_or_else(|| format!("{} missing `eta_file`", w_json_path.display()))?;
            let w_dir = w_json_path.parent().unwrap_or(&snaps_dir);
            let w_bin_path = resolve_safe_child(w_dir, eta_file, "eta_file")?;
            let raw = fs::read(&w_bin_path)
                .map_err(|e| format!("read {}: {e}", w_bin_path.display()))?;
            let nx = wmeta["nx"]
                .as_u64()
                .ok_or_else(|| format!("{} missing `nx`", w_json_path.display()))?
                as usize;
            let ny = wmeta["ny"]
                .as_u64()
                .ok_or_else(|| format!("{} missing `ny`", w_json_path.display()))?
                as usize;
            if nx == 0 || ny == 0 {
                return Err(format!(
                    "{} has invalid zero wave dimensions ({nx}x{ny})",
                    w_json_path.display()
                ));
            }
            let origin = [
                wmeta["origin"][0].as_f64().ok_or("missing wave origin[0]")?,
                wmeta["origin"][1].as_f64().ok_or("missing wave origin[1]")?,
            ];
            let spacing = [
                wmeta["spacing"][0].as_f64().ok_or("missing wave spacing[0]")?,
                wmeta["spacing"][1].as_f64().ok_or("missing wave spacing[1]")?,
            ];
            let sym_y = wmeta["sym_y"].as_bool().unwrap_or(false);
            let expected = nx
                .checked_mul(ny)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| format!("{} wave dimensions overflow ({nx}x{ny})", w_json_path.display()))?;
            if raw.len() != expected {
                return Err(format!(
                    "{} has {} bytes, expected {expected}",
                    w_bin_path.display(),
                    raw.len()
                ));
            }
            match &wave_meta {
                None => {
                    wave_meta = Some(WaveMeta {
                        nx,
                        ny,
                        origin,
                        spacing,
                        sym_y,
                    });
                }
                Some(prev) => {
                    let same = nx == prev.nx
                        && ny == prev.ny
                        && sym_y == prev.sym_y
                        && (origin[0] - prev.origin[0]).abs() <= 1e-9
                        && (origin[1] - prev.origin[1]).abs() <= 1e-9
                        && (spacing[0] - prev.spacing[0]).abs() <= 1e-9
                        && (spacing[1] - prev.spacing[1]).abs() <= 1e-9;
                    if !same {
                        return Err(format!(
                            "inconsistent wave grid metadata at frame {idx}: dims=({nx},{ny}), origin={origin:?}, spacing={spacing:?}, sym_y={sym_y}"
                        ));
                    }
                }
            }
            let mut max_abs = wmeta["max_abs_eta"].as_f64().unwrap_or(0.0);
            if max_abs == 0.0 {
                for chunk in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
                    if v.is_finite() {
                        max_abs = max_abs.max(v.abs());
                    }
                }
            }
            global_max_abs = global_max_abs.max(max_abs);
            packed_chunks.push(raw);
        }

        out_frames.push(Value::Object(entry));
    }

    let any_wave = wave_presence.iter().any(|&b| b);
    let all_wave = wave_presence.iter().all(|&b| b);
    if any_wave && !all_wave {
        let missing: Vec<usize> = wave_presence
            .iter()
            .enumerate()
            .filter_map(|(i, &has)| (!has).then_some(i))
            .take(10)
            .collect();
        return Err(format!(
            "cannot pack mixed frames with missing wave_json into contiguous wavesBin (missing at frame indices {missing:?})"
        ));
    }

    let wave_grid_val = if let Some(wm) = wave_meta {
        let total_bytes: usize = packed_chunks.iter().map(Vec::len).sum();
        let mut combined = Vec::with_capacity(total_bytes);
        for c in &packed_chunks {
            combined.extend_from_slice(c);
        }
        fs::write(&waves_bin_path, &combined)
            .map_err(|e| format!("write {}: {e}", waves_bin_path.display()))?;
        println!(
            "Wrote {} ({}x{}, {:.2} MB)",
            waves_bin_path.display(),
            wm.nx,
            wm.ny,
            (total_bytes as f64) / (1024.0 * 1024.0)
        );
        json!({
            "nx": wm.nx,
            "ny": wm.ny,
            "origin": wm.origin,
            "spacing": wm.spacing,
            "symY": wm.sym_y,
            "wavesBin": waves_bin_name,
            "maxAbsEta": global_max_abs,
        })
    } else {
        Value::Null
    };

    let bundle_name = name.unwrap_or_else(|| {
        fs::canonicalize(&snaps_dir)
            .unwrap_or_else(|_| snaps_dir.clone())
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("trace")
            .to_string()
    });
    let bundle = json!({
        "format": "laminate_6dof_trace_v1",
        "name": bundle_name,
        "brick": brick_ref,
        "pivot": default_pivot,
        "demihullOffset": default_demi,
        "waveGrid": wave_grid_val,
        "frames": out_frames,
    });
    let body = serde_json::to_string_pretty(&bundle).map_err(|e| e.to_string())?;
    fs::write(&json_out_path, format!("{body}\n"))
        .map_err(|e| format!("write {}: {e}", json_out_path.display()))?;
    println!("Wrote {} ({} frames)", json_out_path.display(), out_frames.len());
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Error: {e}");
            ExitCode::FAILURE
        }
    }
}
