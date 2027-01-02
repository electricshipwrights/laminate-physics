//! Snapshot sequence recorder, offline frame discovery, and shared frame compositor for
//! unsteady CFD (`seakeeping tank`, `interfoam dambreak`, `interfoam tank`), `lamx render sequence`,
//! and `lamx view play`.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use lam_artifacts::{
    SdfBrickArtifact, VolumeFieldArtifact, WaveFieldArtifact, WaveFieldMeta,
};
use lam_cfd::{
    InterfoamBodyKind, InterfoamPressureSolver, InterfoamTurbulence,
    InterfoamVofScheme, SdfFoil3DSpec, SdfPoseSpec, SdfTowingTankConfig,
};
use lam_render::{
    FrameLayout, SdfRaymarchRenderer, SdfRenderOptions, SliceAxis, SliceRenderOptions,
    VideoOutputConfig, VideoSequenceSummary, VideoSequenceWriter, render_volume_slice_rgb,
    stack_frames_vertical,
};
use lam_seakeeping::WaveTankFrameSnapshot;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::serve::{LiveFrameInput, LiveServeSession};

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SequenceFrameEntry {
    pub step: usize,
    pub t_s: f64,
    #[serde(default)]
    pub z_ref: f64,
    #[serde(default)]
    pub cg: [f64; 3],
    #[serde(default)]
    pub pivot: [f64; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quat: Option<[f64; 4]>,
    #[serde(default)]
    pub roll_rad: f64,
    #[serde(default)]
    pub pitch_rad: f64,
    #[serde(default)]
    pub yaw_rad: f64,
    #[serde(default)]
    pub demihull_offset: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fx_n: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fy_n: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fz_n: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mx_nm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub my_nm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mz_nm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub course_yaw_rad: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ship_xy: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_co: Option<f64>,
    #[serde(default)]
    pub field_json: Option<String>,
    #[serde(default)]
    pub wave_json: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SequenceManifest {
    pub version: u32,
    pub frames: Vec<SequenceFrameEntry>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SnapshotDirSummary {
    pub dir: String,
    pub manifest: String,
    pub frame_count: usize,
}

#[derive(Clone, Debug)]
pub struct DiscoveredFrame {
    pub step: usize,
    pub t_s: f64,
    pub z_ref: f64,
    pub cg: [f64; 3],
    pub pivot: [f64; 3],
    pub quat: [f64; 4],
    pub pitch_rad: f64,
    pub demihull_offset: f64,
    pub fx_n: Option<f64>,
    pub fy_n: Option<f64>,
    pub fz_n: Option<f64>,
    pub mx_nm: Option<f64>,
    pub my_nm: Option<f64>,
    pub mz_nm: Option<f64>,
    pub max_co: Option<f64>,
    pub field_json: Option<PathBuf>,
    pub wave_json: Option<PathBuf>,
    pub from_manifest: bool,
}

/// Converts intrinsic ZYX Euler angles `(roll, pitch, yaw)` [rad] to unit quaternion `[w, x, y, z]`.
pub fn euler_zyx_to_quat(roll_rad: f64, pitch_rad: f64, yaw_rad: f64) -> [f64; 4] {
    let (sr, cr) = (0.5 * roll_rad).sin_cos();
    let (sp, cp) = (0.5 * pitch_rad).sin_cos();
    let (sy, cy) = (0.5 * yaw_rad).sin_cos();
    let q = [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ];
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n.is_finite() && n > 1e-12 {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

/// Converts unit quaternion `[w, x, y, z]` to intrinsic ZYX Euler angles `(roll, pitch, yaw)` [rad].
pub fn quat_to_euler_zyx_rad(q_in: [f64; 4]) -> [f64; 3] {
    let n = (q_in[0] * q_in[0] + q_in[1] * q_in[1] + q_in[2] * q_in[2] + q_in[3] * q_in[3]).sqrt();
    let [w, x, y, z] = if n.is_finite() && n > 1e-12 {
        [q_in[0] / n, q_in[1] / n, q_in[2] / n, q_in[3] / n]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    };
    let roll = (2.0 * (w * x + y * z)).atan2(1.0 - 2.0 * (x * x + y * y));
    let pitch = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0).asin();
    let yaw = (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z));
    [roll, pitch, yaw]
}

/// Writes numbered `step_XXXXX.field.json` (+ `.field.bin`) and `step_XXXXX.wave.json`
/// (+ `.wave.bin`) snapshots plus a `sequence.json` manifest during an unsteady CFD rollout.
pub struct SnapshotRecorder {
    dir: PathBuf,
    entries: Vec<SequenceFrameEntry>,
}

impl SnapshotRecorder {
    pub fn new(dir: PathBuf) -> Result<Self, String> {
        fs::create_dir_all(&dir)
            .map_err(|e| format!("failed creating snapshots dir {}: {e}", dir.display()))?;
        Ok(Self {
            dir,
            entries: Vec::new(),
        })
    }

    pub fn record(
        &mut self,
        step: usize,
        t_s: f64,
        z_ref: f64,
        cg: [f64; 3],
        pitch_rad: f64,
        field: &VolumeFieldArtifact,
        wave: Option<&WaveFieldArtifact>,
    ) -> Result<(), String> {
        self.record_with_telemetry(
            step, t_s, z_ref, cg, pitch_rad, None, None, None, None, field, wave,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_with_telemetry(
        &mut self,
        step: usize,
        t_s: f64,
        z_ref: f64,
        cg: [f64; 3],
        pitch_rad: f64,
        fx_n: Option<f64>,
        fz_n: Option<f64>,
        my_nm: Option<f64>,
        max_co: Option<f64>,
        field: &VolumeFieldArtifact,
        wave: Option<&WaveFieldArtifact>,
    ) -> Result<(), String> {
        self.record_with_telemetry_6dof(
            step,
            t_s,
            z_ref,
            cg,
            0.0,
            pitch_rad,
            0.0,
            None,
            None,
            fx_n,
            None,
            fz_n,
            None,
            my_nm,
            None,
            max_co,
            field,
            wave,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_with_telemetry_6dof(
        &mut self,
        step: usize,
        t_s: f64,
        z_ref: f64,
        cg: [f64; 3],
        roll_rad: f64,
        pitch_rad: f64,
        yaw_rad: f64,
        course_yaw_rad: Option<f64>,
        ship_xy: Option<[f64; 2]>,
        fx_n: Option<f64>,
        fy_n: Option<f64>,
        fz_n: Option<f64>,
        mx_nm: Option<f64>,
        my_nm: Option<f64>,
        mz_nm: Option<f64>,
        max_co: Option<f64>,
        field: &VolumeFieldArtifact,
        wave: Option<&WaveFieldArtifact>,
    ) -> Result<(), String> {
        let stem = format!("step_{step:05}");
        let base = self.dir.join(&stem);
        let field_path = field.write_laminate(&base)?;
        let field_rel = field_path
            .file_name()
            .and_then(|n| n.to_str())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("{stem}.field.json"));

        let wave_rel = if let Some(wf) = wave {
            let wp = wf.write_laminate(&base)?;
            Some(
                wp.file_name()
                    .and_then(|n| n.to_str())
                    .map(ToString::to_string)
                    .unwrap_or_else(|| format!("{stem}.wave.json")),
            )
        } else {
            None
        };

        self.entries.push(SequenceFrameEntry {
            step,
            t_s,
            z_ref,
            cg,
            pivot: [0.0; 3],
            quat: Some(euler_zyx_to_quat(roll_rad, pitch_rad, yaw_rad)),
            roll_rad,
            pitch_rad,
            yaw_rad,
            demihull_offset: 0.0,
            fx_n,
            fy_n,
            fz_n,
            mx_nm,
            my_nm,
            mz_nm,
            course_yaw_rad,
            ship_xy,
            max_co,
            field_json: Some(field_rel),
            wave_json: wave_rel,
        });
        // Atomically flush `sequence.json` after each recorded snapshot so live viewers
        // (`lamx serve`) can follow unsteady CFD runs in real time with pose & timing metadata.
        self.write_manifest_atomic()?;
        Ok(())
    }

    fn write_manifest_atomic(&self) -> Result<PathBuf, String> {
        let manifest_path = self.dir.join("sequence.json");
        let tmp_path = self.dir.join(".sequence.json.tmp");
        let manifest = SequenceManifest {
            version: 1,
            frames: self.entries.clone(),
        };
        let body = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
        if let Err(e) = fs::write(&tmp_path, body) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("failed writing {}: {e}", tmp_path.display()));
        }
        fs::rename(&tmp_path, &manifest_path).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            format!(
                "failed moving {} -> {}: {e}",
                tmp_path.display(),
                manifest_path.display()
            )
        })?;
        Ok(manifest_path)
    }

    pub fn finish(self) -> Result<SnapshotDirSummary, String> {
        let manifest_path = self.write_manifest_atomic()?;
        Ok(SnapshotDirSummary {
            dir: self.dir.to_string_lossy().into_owned(),
            manifest: manifest_path.to_string_lossy().into_owned(),
            frame_count: self.entries.len(),
        })
    }
}

fn trailing_number(s: &str) -> Option<u64> {
    let digits: String = s
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_digit())
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse().ok()
    }
}

fn resolve_manifest_child(dir: &Path, rel: &str) -> Result<PathBuf, String> {
    if rel.trim().is_empty() {
        return Err(format!(
            "sequence manifest entry path must not be empty in {}",
            dir.display()
        ));
    }
    let p = Path::new(rel);
    if p.is_absolute()
        || p.components().any(|c| {
            matches!(
                c,
                std::path::Component::ParentDir
                    | std::path::Component::RootDir
                    | std::path::Component::Prefix(_)
            )
        })
    {
        return Err(format!(
            "sequence manifest entry `{rel}` must be a relative path inside {}",
            dir.display()
        ));
    }
    let mut cur = dir.to_path_buf();
    for comp in p.components() {
        if let std::path::Component::Normal(seg) = comp {
            cur.push(seg);
            if fs::symlink_metadata(&cur).is_ok_and(|m| m.file_type().is_symlink()) {
                return Err(format!(
                    "sequence manifest entry `{rel}` must not traverse symlinks inside {}",
                    dir.display()
                ));
            }
        }
    }
    Ok(cur)
}

/// Reads only the lightweight `.wave.json` metadata (`WaveFieldMeta.max_abs_eta`) without
/// loading the sibling `.wave.bin` payload.
pub fn read_wave_meta_max_abs(path: &Path) -> Option<f64> {
    let raw = fs::read_to_string(path).ok()?;
    let meta: WaveFieldMeta = serde_json::from_str(&raw).ok()?;
    let v = meta.max_abs_eta as f64;
    v.is_finite().then_some(v)
}

/// Returns `true` iff the volume field has an actual air-water free-surface interface in `alpha`
/// (both air cells `< 0.25` and water cells `> 0.75`), preventing bogus ceiling wave sheets on
/// single-phase (`SinglePhaseFrozen`) volumes.
pub fn has_air_water_interface(vf: &VolumeFieldArtifact) -> bool {
    let Some(alpha) = vf.scalars.get("alpha") else {
        return false;
    };
    let bc_opt = vf.scalars.get("bc");
    let mut has_air = false;
    let mut has_water = false;
    for (i, &a) in alpha.iter().enumerate() {
        if let Some(bc) = bc_opt
            && bc.get(i).copied().unwrap_or(0.0) <= -0.5
        {
            continue;
        }
        if a < 0.25 {
            has_air = true;
        }
        if a > 0.75 {
            has_water = true;
        }
        if has_air && has_water {
            return true;
        }
    }
    false
}

/// Discovers an ordered list of CFD frames from a snapshot directory:
/// 1. Reads `sequence.json` manifest if present (preserving step numbers, times, `z_ref`, and 2-DOF pose).
/// 2. Otherwise scans for `*.field.json` and `*.wave.json` files and pairs matching stems in natural order.
pub fn discover_sequence_frames(dir: &Path) -> Result<Vec<DiscoveredFrame>, String> {
    if !dir.is_dir() {
        return Err(format!(
            "snapshots directory does not exist or is not a directory: {}",
            dir.display()
        ));
    }
    let manifest_path = dir.join("sequence.json");
    if manifest_path.is_file() {
        let raw = fs::read_to_string(&manifest_path)
            .map_err(|e| format!("failed reading {}: {e}", manifest_path.display()))?;
        let manifest: SequenceManifest = serde_json::from_str(&raw)
            .map_err(|e| format!("invalid sequence manifest {}: {e}", manifest_path.display()))?;
        if manifest.version != 1 {
            return Err(format!(
                "unsupported sequence manifest version {} in {} (expected 1)",
                manifest.version,
                manifest_path.display()
            ));
        }
        if manifest.frames.is_empty() {
            return Err(format!(
                "sequence manifest {} contains zero frames",
                manifest_path.display()
            ));
        }
        let mut out = Vec::with_capacity(manifest.frames.len());
        for f in manifest.frames {
            let field_json = match f.field_json {
                Some(ref r) => Some(resolve_manifest_child(dir, r)?),
                None => None,
            };
            let wave_json = match f.wave_json {
                Some(ref r) => Some(resolve_manifest_child(dir, r)?),
                None => None,
            };
            let (quat, pitch_rad) = match f.quat {
                Some(q_raw) => {
                    let n = (q_raw[0] * q_raw[0]
                        + q_raw[1] * q_raw[1]
                        + q_raw[2] * q_raw[2]
                        + q_raw[3] * q_raw[3])
                        .sqrt();
                    let q = if n.is_finite() && n > 1e-12 {
                        [q_raw[0] / n, q_raw[1] / n, q_raw[2] / n, q_raw[3] / n]
                    } else {
                        [1.0, 0.0, 0.0, 0.0]
                    };
                    let [_r, p, _y] = quat_to_euler_zyx_rad(q);
                    (q, p)
                }
                None => (
                    euler_zyx_to_quat(f.roll_rad, f.pitch_rad, f.yaw_rad),
                    f.pitch_rad,
                ),
            };
            out.push(DiscoveredFrame {
                step: f.step,
                t_s: f.t_s,
                z_ref: f.z_ref,
                cg: f.cg,
                pivot: f.pivot,
                quat,
                pitch_rad,
                demihull_offset: f.demihull_offset,
                fx_n: f.fx_n,
                fy_n: f.fy_n,
                fz_n: f.fz_n,
                mx_nm: f.mx_nm,
                my_nm: f.my_nm,
                mz_nm: f.mz_nm,
                max_co: f.max_co,
                field_json,
                wave_json,
                from_manifest: true,
            });
        }
        return Ok(out);
    }

    let mut by_stem: BTreeMap<String, (Option<PathBuf>, Option<PathBuf>)> = BTreeMap::new();
    let rd = fs::read_dir(dir)
        .map_err(|e| format!("failed reading directory {}: {e}", dir.display()))?;
    for entry in rd {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        if !fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_file()) {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|n| n.to_str()).map(ToString::to_string) else {
            continue;
        };
        if let Some(stem) = fname.strip_suffix(".field.json") {
            by_stem.entry(stem.to_string()).or_default().0 = Some(path);
        } else if let Some(stem) = fname.strip_suffix(".wave.json") {
            by_stem.entry(stem.to_string()).or_default().1 = Some(path);
        }
    }
    if by_stem.is_empty() {
        return Err(format!(
            "no `sequence.json`, `*.field.json`, or `*.wave.json` files found in {}",
            dir.display()
        ));
    }

    let mut keyed: Vec<(Option<u64>, String, Option<PathBuf>, Option<PathBuf>)> = by_stem
        .into_iter()
        .map(|(stem, (f, w))| (trailing_number(&stem), stem, f, w))
        .collect();
    // Strict total order: numbered stems sort numerically first, followed by unnumbered stems lexicographically.
    keyed.sort_by(|a, b| match (a.0, b.0) {
        (Some(na), Some(nb)) => na.cmp(&nb).then_with(|| a.1.cmp(&b.1)),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => a.1.cmp(&b.1),
    });

    Ok(keyed
        .into_iter()
        .enumerate()
        .map(|(idx, (num, _stem, field_json, wave_json))| DiscoveredFrame {
            step: num.map(|v| v as usize).unwrap_or(idx),
            t_s: idx as f64,
            z_ref: 0.0,
            cg: [0.0; 3],
            pivot: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            pitch_rad: 0.0,
            demihull_offset: 0.0,
            fx_n: None,
            fy_n: None,
            fz_n: None,
            mx_nm: None,
            my_nm: None,
            mz_nm: None,
            max_co: None,
            field_json,
            wave_json,
            from_manifest: false,
        })
        .collect())
}

/// Composites one frame in `3d`, `slice`, or `split` layout from an optional `VolumeFieldArtifact`,
/// optional `WaveFieldArtifact`, and full 6-DOF hull pose (`cg`, `pivot`, `quat`, `demihull_offset`).
#[allow(clippy::too_many_arguments)]
pub fn render_frame_rgb_6dof(
    layout: FrameLayout,
    renderer: Option<&SdfRaymarchRenderer>,
    brick: Option<&SdfBrickArtifact>,
    base_sdf_opts: &SdfRenderOptions,
    slice_opts: &SliceRenderOptions,
    field: Option<&VolumeFieldArtifact>,
    wave: Option<&WaveFieldArtifact>,
    cg: [f64; 3],
    pivot: [f64; 3],
    quat: [f64; 4],
    demihull_offset: f64,
) -> Result<(u32, u32, Vec<u8>), String> {
    let mut sdf_opts = base_sdf_opts.clone();
    sdf_opts.cg = cg;
    sdf_opts.pivot = pivot;
    sdf_opts.quat = quat;
    sdf_opts.demihull_offset = demihull_offset;

    match (layout, renderer, brick) {
        (FrameLayout::Raymarch3d, Some(r), Some(b)) => {
            let rgb = r.render_rgb(b, wave, None, &sdf_opts)?;
            Ok((sdf_opts.width, sdf_opts.height, rgb))
        }
        (FrameLayout::Split, Some(r), Some(b)) => {
            let vf = field.ok_or_else(|| {
                "`split` layout requires volume field snapshots (`.field.json`) for the 2D slice panel"
                    .to_string()
            })?;
            // Match `render_volume_slice_rgb`'s 128 px minimum width so top and bottom panels align.
            let eff_w = sdf_opts.width.max(128);
            sdf_opts.width = eff_w;
            let top_rgb = r.render_rgb(b, wave, None, &sdf_opts)?;
            let mut s_opts = slice_opts.clone();
            s_opts.width = eff_w;
            let (sw, sh, bot_rgb, _) = render_volume_slice_rgb(vf, &s_opts)?;
            stack_frames_vertical(sw, sdf_opts.height, &top_rgb, sh, &bot_rgb)
        }
        (FrameLayout::Slice2d, _, _) => {
            let vf = field.ok_or_else(|| {
                "`slice` layout requires volume field snapshots (`.field.json`)".to_string()
            })?;
            let (sw, sh, rgb, _) = render_volume_slice_rgb(vf, slice_opts)?;
            Ok((sw, sh, rgb))
        }
        (FrameLayout::Raymarch3d | FrameLayout::Split, _, _) => Err(format!(
            "`{layout}` layout requires `--brick <hull.sdf>` for 3D raymarching (or use `--layout slice`)"
        )),
    }
}

/// Composites one frame in `3d`, `slice`, or `split` layout from an optional `VolumeFieldArtifact`,
/// optional `WaveFieldArtifact`, and optional 2-DOF hull pose (`cg`, `pitch_rad`).
#[allow(clippy::too_many_arguments)]
pub fn render_frame_rgb(
    layout: FrameLayout,
    renderer: Option<&SdfRaymarchRenderer>,
    brick: Option<&SdfBrickArtifact>,
    base_sdf_opts: &SdfRenderOptions,
    slice_opts: &SliceRenderOptions,
    field: Option<&VolumeFieldArtifact>,
    wave: Option<&WaveFieldArtifact>,
    cg: [f64; 3],
    pitch_rad: f64,
) -> Result<(u32, u32, Vec<u8>), String> {
    let (sp, cp) = (0.5 * pitch_rad).sin_cos();
    render_frame_rgb_6dof(
        layout,
        renderer,
        brick,
        base_sdf_opts,
        slice_opts,
        field,
        wave,
        cg,
        base_sdf_opts.pivot,
        [cp, 0.0, sp, 0.0],
        base_sdf_opts.demihull_offset,
    )
}

/// Renders an entire directory of saved `.field.json` / `.wave.json` snapshots into any combination
/// of APNG, MP4, storyboard PNG, and numbered PNG frames without re-running CFD.
#[allow(clippy::too_many_arguments)]
pub fn render_snapshot_sequence(
    snapshots_dir: &Path,
    brick: Option<&SdfBrickArtifact>,
    renderer: Option<&SdfRaymarchRenderer>,
    layout: FrameLayout,
    base_sdf_opts: &SdfRenderOptions,
    slice_opts: &SliceRenderOptions,
    vid_cfg: VideoOutputConfig,
    z_ref_override: Option<f64>,
) -> Result<VideoSequenceSummary, String> {
    if !vid_cfg.any_enabled() {
        return Err(
            "render sequence requires at least one output (`--apng`, `--mp4`, `--storyboard`, or `--frames-dir`)"
                .to_string(),
        );
    }
    let frames = discover_sequence_frames(snapshots_dir)?;
    let need_3d = matches!(layout, FrameLayout::Raymarch3d | FrameLayout::Split);
    let need_slice = matches!(layout, FrameLayout::Slice2d | FrameLayout::Split);
    if need_3d && (brick.is_none() || renderer.is_none()) {
        return Err(format!(
            "`{layout}` layout requires `--brick <hull.sdf>` for 3D raymarching (or use `--layout slice`)"
        ));
    }
    if need_slice && frames.iter().any(|f| f.field_json.is_none()) {
        return Err(format!(
            "`{layout}` layout requires `.field.json` snapshots in {}, but some frames only have `.wave.json` (use `--layout 3d --brick <hull.sdf>`)",
            snapshots_dir.display()
        ));
    }

    // Pre-scan lightweight `.wave.json` metadata when 3D water rendering is enabled so
    // `wave_max_amp_ref` stays globally consistent across frames without reading `.wave.bin` twice.
    let mut eff_sdf_opts = base_sdf_opts.clone();
    let want_3d_water = need_3d && eff_sdf_opts.show_water;
    if want_3d_water && eff_sdf_opts.wave_max_amp_ref.is_none() {
        let mut global_max = 0.0f64;
        for f in &frames {
            if let Some(wp) = &f.wave_json
                && let Some(m) = read_wave_meta_max_abs(wp)
            {
                global_max = global_max.max(m);
            }
        }
        if global_max > 1.0e-6 {
            eff_sdf_opts.wave_max_amp_ref = Some(global_max);
        }
    }

    let mut writer = VideoSequenceWriter::new(vid_cfg)?;
    for f in &frames {
        // Respect explicit `wave_json: None` in `sequence.json` (e.g. single-phase frozen)
        // unless caller explicitly overrides `z_ref`.
        let allow_field_wave_fallback =
            want_3d_water && f.wave_json.is_none() && (!f.from_manifest || z_ref_override.is_some());
        let vf = if need_slice || (allow_field_wave_fallback && f.field_json.is_some()) {
            match &f.field_json {
                Some(fp) => Some(VolumeFieldArtifact::read_laminate(fp)?),
                None => None,
            }
        } else {
            None
        };
        let wf = if want_3d_water {
            if let Some(wp) = &f.wave_json {
                Some(WaveFieldArtifact::read_laminate(wp)?)
            } else if allow_field_wave_fallback
                && let Some(field) = &vf
                && has_air_water_interface(field)
            {
                let zr = z_ref_override.unwrap_or(f.z_ref);
                field.extract_wave_field(zr, false).ok()
            } else {
                None
            }
        } else {
            None
        };
        let pivot = if f.pivot != [0.0; 3] {
            f.pivot
        } else {
            eff_sdf_opts.pivot
        };
        let demihull_offset = if f.demihull_offset > 0.0 {
            f.demihull_offset
        } else {
            eff_sdf_opts.demihull_offset
        };
        let (w, h, rgb) = render_frame_rgb_6dof(
            layout,
            renderer,
            brick,
            &eff_sdf_opts,
            slice_opts,
            vf.as_ref(),
            wf.as_ref(),
            f.cg,
            pivot,
            f.quat,
            demihull_offset,
        )?;
        writer.push_frame(w, h, rgb)?;
    }
    writer.finish()
}

/// Shared unsteady frame capture sink unifying video encoding, snapshot recording, and live-serve
/// telemetry streaming across `seakeeping tank`, `interfoam dambreak`, and `interfoam tank`
/// (both CLI and workflow modes).
pub struct FrameCaptureSink<'a> {
    layout: FrameLayout,
    renderer: Option<&'a SdfRaymarchRenderer>,
    brick: Option<&'a SdfBrickArtifact>,
    sdf_opts: SdfRenderOptions,
    slice_opts: SliceRenderOptions,
    writer: Option<VideoSequenceWriter>,
    recorder: Option<SnapshotRecorder>,
    live: Option<&'a LiveServeSession>,
}

impl<'a> FrameCaptureSink<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        layout: FrameLayout,
        renderer: Option<&'a SdfRaymarchRenderer>,
        brick: Option<&'a SdfBrickArtifact>,
        sdf_opts: SdfRenderOptions,
        slice_opts: SliceRenderOptions,
        vid_cfg: Option<VideoOutputConfig>,
        snapshots_dir: Option<PathBuf>,
        live: Option<&'a LiveServeSession>,
    ) -> Result<Self, String> {
        let writer = match vid_cfg {
            Some(cfg) if cfg.any_enabled() => Some(VideoSequenceWriter::new(cfg)?),
            _ => None,
        };
        let recorder = match snapshots_dir {
            Some(dir) => Some(SnapshotRecorder::new(dir)?),
            None => None,
        };
        Ok(Self {
            layout,
            renderer,
            brick,
            sdf_opts,
            slice_opts,
            writer,
            recorder,
            live,
        })
    }

    pub fn push_tank_frame(&mut self, snap: &WaveTankFrameSnapshot) -> Result<(), String> {
        if let Some(rec) = self.recorder.as_mut() {
            rec.record_with_telemetry_6dof(
                snap.step,
                snap.t_s,
                0.0,
                snap.cg,
                snap.roll_rad,
                snap.pitch_rad,
                snap.yaw_rad,
                Some(snap.course_yaw_rad),
                Some(snap.ship_xy),
                Some(snap.fx_n),
                Some(snap.fy_n),
                Some(snap.fz_n),
                Some(snap.mx_nm),
                Some(snap.my_nm),
                Some(snap.mz_nm),
                Some(snap.max_co),
                &snap.field,
                Some(&snap.wave),
            )?;
        }
        if let Some(ls) = self.live {
            ls.push_frame(LiveFrameInput {
                step: snap.step,
                t_s: snap.t_s,
                z_ref: 0.0,
                cg: snap.cg,
                pitch_rad: snap.pitch_rad,
                fx_n: Some(snap.fx_n),
                fz_n: Some(snap.fz_n),
                my_nm: Some(snap.my_nm),
                max_co: Some(snap.max_co),
                field: Some(snap.field.clone()),
                wave: Some(snap.wave.clone()),
            });
        }
        if let Some(wr) = self.writer.as_mut() {
            let (w, h, rgb) = render_frame_rgb_6dof(
                self.layout,
                self.renderer,
                self.brick,
                &self.sdf_opts,
                &self.slice_opts,
                Some(&snap.field),
                Some(&snap.wave),
                snap.cg,
                self.sdf_opts.pivot,
                euler_zyx_to_quat(snap.roll_rad, snap.pitch_rad, snap.yaw_rad),
                self.sdf_opts.demihull_offset,
            )?;
            wr.push_frame(w, h, rgb)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_field_frame(
        &mut self,
        step: usize,
        t_s: f64,
        z_ref: f64,
        cg: [f64; 3],
        pitch_rad: f64,
        field: &VolumeFieldArtifact,
        wave: Option<&WaveFieldArtifact>,
    ) -> Result<(), String> {
        if let Some(rec) = self.recorder.as_mut() {
            rec.record(step, t_s, z_ref, cg, pitch_rad, field, wave)?;
        }
        if let Some(ls) = self.live {
            ls.push_frame(LiveFrameInput {
                step,
                t_s,
                z_ref,
                cg,
                pitch_rad,
                fx_n: None,
                fz_n: None,
                my_nm: None,
                max_co: None,
                field: Some(field.clone()),
                wave: wave.cloned(),
            });
        }
        if let Some(wr) = self.writer.as_mut() {
            let (w, h, rgb) = render_frame_rgb(
                self.layout,
                self.renderer,
                self.brick,
                &self.sdf_opts,
                &self.slice_opts,
                Some(field),
                wave,
                cg,
                pitch_rad,
            )?;
            wr.push_frame(w, h, rgb)?;
        }
        Ok(())
    }

    pub fn finish(
        self,
    ) -> Result<(Option<VideoSequenceSummary>, Option<SnapshotDirSummary>), String> {
        let vid_sum = match self.writer {
            Some(wr) => Some(wr.finish()?),
            None => None,
        };
        let snap_sum = match self.recorder {
            Some(rec) => Some(rec.finish()?),
            None => None,
        };
        Ok((vid_sum, snap_sum))
    }
}

/// Shared InterFoam towing-tank body + configuration builder used by both CLI (`lamx interfoam tank`)
/// and workflow (`interfoam.tank`) modes.
#[allow(clippy::too_many_arguments)]
pub fn build_interfoam_tank_spec(
    brick: Option<SdfBrickArtifact>,
    preset: &str,
    alpha_deg: f64,
    dx: f64,
    dt: Option<f64>,
    u_inf: f64,
    z_ref: f64,
    stretched: bool,
    turbulence: InterfoamTurbulence,
    use_pcg: bool,
    vof_scheme: InterfoamVofScheme,
    steps: usize,
) -> Result<(InterfoamBodyKind, Option<SdfBrickArtifact>, SdfTowingTankConfig), String> {
    let pressure_solver = if use_pcg {
        InterfoamPressureSolver::MgPcg8
    } else {
        InterfoamPressureSolver::Mg5
    };
    let (body, brick_for_render, mut cfg) = if let Some(art) = brick {
        let c = SdfTowingTankConfig::auto_for_brick(&art, dx, u_inf, stretched, steps);
        (InterfoamBodyKind::Brick(art.clone()), Some(art), c)
    } else {
        let (foils, dims, grid_origin, pose) = match preset.to_ascii_lowercase().as_str() {
            "h105-tstrut" | "h105" => {
                let nx = ((2.4 / dx).ceil() as usize).clamp(24, 128);
                let ny = ((1.2 / dx).ceil() as usize).clamp(12, 64);
                let nz = ((1.4 / dx).ceil() as usize).clamp(16, 64);
                let n_below = ((0.65 * (nz as f64)).round() as usize)
                    .clamp(3, nz.saturating_sub(2).max(3));
                let z0 = z_ref - (n_below as f64) * dx;
                (
                    SdfFoil3DSpec::h105_with_tstrut(alpha_deg),
                    [nx, ny, nz],
                    [-0.2, -0.5 * (ny as f64) * dx, z0],
                    SdfPoseSpec::default(),
                )
            }
            "amc-naca0009" | "amc0009" => {
                let nx = ((0.96 / dx).ceil() as usize).clamp(24, 128);
                let ny = ((0.60 / dx).ceil() as usize).clamp(12, 64);
                let nz = ((0.60 / dx).ceil() as usize).clamp(16, 64);
                let x0 = -0.35 * (nx as f64) * dx;
                let y0 = -dx; // root at y = 0 flush with iy = 0 wall face
                let closed_submerged = matches!(vof_scheme, InterfoamVofScheme::SinglePhaseFrozen);
                let n_below = if closed_submerged {
                    nz / 2
                } else {
                    ((0.65 * (nz as f64)).round() as usize).clamp(3, nz.saturating_sub(2).max(3))
                };
                let z0 = z_ref - (n_below as f64) * dx;
                let mut pose = SdfPoseSpec::default();
                if !closed_submerged && z_ref < 0.12 {
                    // Keep foil cleanly submerged below free surface `z_ref` and above tank floor.
                    let submerge = (0.24_f64).min(0.45 * (n_below as f64) * dx);
                    pose.cg[2] = z_ref - submerge;
                }
                (
                    vec![SdfFoil3DSpec::amc_naca0009(alpha_deg)],
                    [nx, ny, nz],
                    [x0, y0, z0],
                    pose,
                )
            }
            other => return Err(format!("unknown craft preset `{other}`")),
        };
        let c = SdfTowingTankConfig {
            dims,
            grid_origin,
            dx,
            dt: dt.unwrap_or_else(|| (0.25 * dx / u_inf.abs().max(1.0)).min(0.01)),
            z_ref,
            u_inf,
            pose,
            stretched,
            turbulence,
            pressure_solver,
            vof_scheme,
            steps,
            diag_every: (steps / 4).max(1),
        };
        (
            InterfoamBodyKind::Craft {
                brick: None,
                foils,
            },
            None,
            c,
        )
    };
    if let Some(d) = dt {
        cfg.dt = d;
    }
    cfg.z_ref = z_ref;
    cfg.turbulence = turbulence;
    cfg.vof_scheme = vof_scheme;
    cfg.pressure_solver = pressure_solver;
    Ok((body, brick_for_render, cfg))
}

pub fn make_seakeeping_tank_render_opts(
    video_width: u32,
    video_height: u32,
    ssaa: u32,
    wave_amp_scale: f64,
    wave_ref: Option<f64>,
    slice_field: String,
) -> (SdfRenderOptions, SliceRenderOptions) {
    let sdf_opts = SdfRenderOptions {
        width: video_width,
        height: video_height,
        ssaa,
        show_water: true,
        show_lines: true,
        wave_amp_scale,
        wave_max_amp_ref: wave_ref,
        lock_camera_to_rest_pose: true,
        ..SdfRenderOptions::default()
    };
    let slice_opts = SliceRenderOptions {
        field: slice_field,
        axis: SliceAxis::Y,
        coord: Some(0.0),
        width: video_width,
        ..SliceRenderOptions::default()
    };
    (sdf_opts, slice_opts)
}

#[allow(clippy::too_many_arguments)]
pub fn export_volume_field_if_requested(
    want_field: bool,
    vf: &VolumeFieldArtifact,
    precomputed_wave: Option<&WaveFieldArtifact>,
    z_ref: f64,
    vtr: Option<&Path>,
    field_out: Option<&Path>,
    wave_out: Option<&Path>,
    iso_stl: Option<&Path>,
) -> Result<Option<Value>, String> {
    if !want_field {
        return Ok(None);
    }
    crate::export_volume_field(vf, precomputed_wave, z_ref, vtr, field_out, wave_out, iso_stl)
        .map(Some)
}
