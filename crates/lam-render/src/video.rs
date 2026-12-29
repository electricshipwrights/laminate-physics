//! Frame-sequence compositor & animation exporter for unsteady CFD and irregular-sea rollouts:
//! - Pure-Rust **APNG** (`write_rgb_apng`, zero dependencies, plays in browsers & QuickLook),
//! - Multi-frame **Storyboard PNG** (`3x2` / `4x2` grid for instant Rex side-panel preview),
//! - Numbered **PNG frames directory**,
//! - **MP4 video** via `ffmpeg` rawvideo stdin pipe (when `ffmpeg` is available on `PATH`).

use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::str::FromStr;

use lam_artifacts::{write_rgb_apng, write_rgb_png};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum FrameLayout {
    /// 3D raymarched hull + dynamic wave surface (`render_two_level_sdf`).
    #[default]
    Raymarch3d,
    /// 2D orthogonal CFD slice (e.g. centerline VOF `alpha` or `u_mag`).
    Slice2d,
    /// Stacked composite: 3D raymarched hull + waves on top, 2D centerline CFD slice below.
    Split,
}

impl fmt::Display for FrameLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Raymarch3d => f.write_str("3d"),
            Self::Slice2d => f.write_str("slice"),
            Self::Split => f.write_str("split"),
        }
    }
}

impl FromStr for FrameLayout {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "3d" | "raymarch" | "raymarch3d" => Ok(Self::Raymarch3d),
            "slice" | "2d" | "slice2d" => Ok(Self::Slice2d),
            "split" | "composite" | "both" => Ok(Self::Split),
            other => Err(format!(
                "unknown frame layout `{other}` (expected 3d|slice|split)"
            )),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct VideoOutputConfig {
    /// Target playback frames per second (used for APNG frame delay & MP4 `-r`).
    #[serde(default = "default_fps")]
    pub fps: u32,
    /// Optional pure-Rust Animated PNG (`.apng` / `.png`) output path (zero external dependencies).
    pub apng: Option<PathBuf>,
    /// Optional H.264 `.mp4` output path (requires `ffmpeg` on `PATH`).
    pub mp4: Option<PathBuf>,
    /// Optional multi-frame keyframe contact-sheet PNG (ideal for Rex side-panel inspection).
    pub storyboard: Option<PathBuf>,
    /// Optional directory to write numbered `frame_0000.png`, `frame_0001.png`, ...
    pub frames_dir: Option<PathBuf>,
    /// Columns in storyboard contact sheet (default `3`).
    #[serde(default = "default_sb_cols")]
    pub storyboard_cols: u32,
    /// Maximum keyframes included in storyboard contact sheet (default `6`).
    #[serde(default = "default_sb_max")]
    pub storyboard_max_frames: usize,
}

fn default_fps() -> u32 {
    15
}
fn default_sb_cols() -> u32 {
    3
}
fn default_sb_max() -> usize {
    6
}

impl Default for VideoOutputConfig {
    fn default() -> Self {
        Self {
            fps: default_fps(),
            apng: None,
            mp4: None,
            storyboard: None,
            frames_dir: None,
            storyboard_cols: default_sb_cols(),
            storyboard_max_frames: default_sb_max(),
        }
    }
}

impl VideoOutputConfig {
    pub fn any_enabled(&self) -> bool {
        self.apng.is_some()
            || self.mp4.is_some()
            || self.storyboard.is_some()
            || self.frames_dir.is_some()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct VideoSequenceSummary {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub frame_count: usize,
    pub apng: Option<String>,
    pub mp4: Option<String>,
    pub storyboard: Option<String>,
    pub frames_dir: Option<String>,
}

/// Stacks a top RGB frame `(w, h_top)` and bottom RGB frame `(w, h_bot)` vertically with a
/// clean 4-pixel slate separator bar. Both frames must share the exact same width `w`.
pub fn stack_frames_vertical(
    w: u32,
    h_top: u32,
    top_rgb: &[u8],
    h_bot: u32,
    bot_rgb: &[u8],
) -> Result<(u32, u32, Vec<u8>), String> {
    let expected_top = (w as usize) * (h_top as usize) * 3;
    let expected_bot = (w as usize) * (h_bot as usize) * 3;
    if top_rgb.len() != expected_top || bot_rgb.len() != expected_bot {
        return Err("stack_frames_vertical: mismatched RGB buffer dimensions".to_string());
    }
    let sep_h: u32 = 4;
    let total_h = h_top + sep_h + h_bot;
    let mut out = Vec::with_capacity((w as usize) * (total_h as usize) * 3);
    out.extend_from_slice(top_rgb);
    for _ in 0..((w as usize) * (sep_h as usize)) {
        out.extend_from_slice(&[15, 23, 42]);
    }
    out.extend_from_slice(bot_rgb);
    Ok((w, total_h, out))
}

/// Composes a clean `cols x rows` contact-sheet storyboard PNG from evenly spaced frames.
pub fn write_storyboard_png(
    path: &Path,
    frame_w: u32,
    frame_h: u32,
    frames: &[Vec<u8>],
    cols: u32,
    max_frames: usize,
) -> Result<(u32, u32), String> {
    if frames.is_empty() {
        return Err("storyboard requires at least one frame".to_string());
    }
    let n_pick = frames.len().min(max_frames.max(1));
    let mut indices = Vec::with_capacity(n_pick);
    if n_pick == 1 {
        indices.push(frames.len() - 1);
    } else {
        for i in 0..n_pick {
            let idx = (i * (frames.len() - 1)) / (n_pick - 1);
            indices.push(idx);
        }
    }

    let c = cols.max(1).min(n_pick as u32);
    let r = (n_pick as u32).div_ceil(c);
    let pad: u32 = 8;
    let total_w = c * frame_w + (c + 1) * pad;
    let total_h = r * frame_h + (r + 1) * pad;

    let mut canvas = vec![0u8; (total_w as usize) * (total_h as usize) * 3];
    for p in canvas.chunks_exact_mut(3) {
        p[0] = 15;
        p[1] = 23;
        p[2] = 42;
    }

    for (tile_i, &frame_idx) in indices.iter().enumerate() {
        let tc = (tile_i as u32) % c;
        let tr = (tile_i as u32) / c;
        let ox = pad + tc * (frame_w + pad);
        let oy = pad + tr * (frame_h + pad);
        let src = &frames[frame_idx];
        let row_bytes = (frame_w as usize) * 3;
        for y in 0..(frame_h as usize) {
            let src_off = y * row_bytes;
            let dst_off = (((oy as usize) + y) * (total_w as usize) + (ox as usize)) * 3;
            canvas[dst_off..dst_off + row_bytes].copy_from_slice(&src[src_off..src_off + row_bytes]);
        }
    }

    write_rgb_png(path, total_w, total_h, &canvas)?;
    Ok((total_w, total_h))
}

/// Streams rendered RGB frames to any combination of APNG, MP4 (`ffmpeg`), storyboard PNG, and
/// numbered PNG frames.
pub struct VideoSequenceWriter {
    cfg: VideoOutputConfig,
    width: u32,
    height: u32,
    frame_count: usize,
    buffered: Vec<Vec<u8>>,
    ffmpeg_child: Option<Child>,
}

impl VideoSequenceWriter {
    pub fn new(cfg: VideoOutputConfig) -> Result<Self, String> {
        if let Some(dir) = &cfg.frames_dir {
            fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
        }
        Ok(Self {
            cfg,
            width: 0,
            height: 0,
            frame_count: 0,
            buffered: Vec::new(),
            ffmpeg_child: None,
        })
    }

    pub fn push_frame(&mut self, width: u32, height: u32, rgb: Vec<u8>) -> Result<(), String> {
        let expected = (width as usize) * (height as usize) * 3;
        if rgb.len() != expected {
            return Err(format!(
                "video frame RGB len {} != {}x{}x3",
                rgb.len(),
                width,
                height
            ));
        }
        if self.frame_count == 0 {
            self.width = width;
            self.height = height;
            if let Some(mp4_path) = &self.cfg.mp4 {
                if let Some(parent) = mp4_path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)
                        .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
                }
                // H.264 yuv420p requires even width & height; pad automatically if needed via vf pad.
                let child = Command::new("ffmpeg")
                    .args([
                        "-y",
                        "-loglevel",
                        "error",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-s",
                        &format!("{width}x{height}"),
                        "-r",
                        &self.cfg.fps.clamp(1, 120).to_string(),
                        "-i",
                        "-",
                        "-vf",
                        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                    ])
                    .arg(mp4_path)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::null())
                    .stderr(Stdio::piped())
                    .spawn()
                    .map_err(|e| {
                        format!(
                            "failed to launch `ffmpeg` for MP4 encoding ({e}). Install `ffmpeg` (e.g. `brew install ffmpeg`) or use `--apng` / `--storyboard` / `--frames-dir` (zero external dependencies)."
                        )
                    })?;
                self.ffmpeg_child = Some(child);
            }
        } else if width != self.width || height != self.height {
            return Err(format!(
                "video frame #{} size {}x{} does not match initial {}x{}",
                self.frame_count, width, height, self.width, self.height
            ));
        }

        if let Some(dir) = &self.cfg.frames_dir {
            let p = dir.join(format!("frame_{:04}.png", self.frame_count));
            write_rgb_png(&p, width, height, &rgb)?;
        }
        if let Some(child) = &mut self.ffmpeg_child
            && let Some(stdin) = child.stdin.as_mut()
        {
            stdin
                .write_all(&rgb)
                .map_err(|e| format!("ffmpeg stdin write failed: {e}"))?;
        }
        if self.cfg.apng.is_some() || self.cfg.storyboard.is_some() {
            self.buffered.push(rgb);
        }
        self.frame_count += 1;
        Ok(())
    }

    pub fn finish(mut self) -> Result<VideoSequenceSummary, String> {
        if self.frame_count == 0 {
            return Err("no video frames were captured".to_string());
        }
        if let Some(mut child) = self.ffmpeg_child.take() {
            drop(child.stdin.take());
            let out = child
                .wait_with_output()
                .map_err(|e| format!("waiting for ffmpeg failed: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "ffmpeg exited with {}: {}",
                    out.status,
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
        }
        if let Some(apng_path) = &self.cfg.apng {
            let refs: Vec<&[u8]> = self.buffered.iter().map(Vec::as_slice).collect();
            write_rgb_apng(apng_path, self.width, self.height, &refs, self.cfg.fps)?;
        }
        if let Some(sb_path) = &self.cfg.storyboard {
            write_storyboard_png(
                sb_path,
                self.width,
                self.height,
                &self.buffered,
                self.cfg.storyboard_cols,
                self.cfg.storyboard_max_frames,
            )?;
        }
        Ok(VideoSequenceSummary {
            width: self.width,
            height: self.height,
            fps: self.cfg.fps,
            frame_count: self.frame_count,
            apng: self.cfg.apng.map(|p| p.display().to_string()),
            mp4: self.cfg.mp4.map(|p| p.display().to_string()),
            storyboard: self.cfg.storyboard.map(|p| p.display().to_string()),
            frames_dir: self.cfg.frames_dir.map(|p| p.display().to_string()),
        })
    }
}
