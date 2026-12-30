//! Zero-dependency HTTP/1.1 + Server-Sent Events (SSE) interactive remote viewer for `lamx`
//! (`lamx serve` and in-process `--serve` on live solver / workflow runs).
//!
//! Designed for Tailscale (`--tailscale`) and remote SSH viewing of both static artifacts and
//! live unsteady CFD / `@grad` optimization runs, reusing `lam-render`'s cached GPU/CPU 3D SDF
//! raymarcher (multi-brick comparison + `@grad` adjoint sensitivity) and 2D slice / wave renderers.

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, UNIX_EPOCH};

use lam_artifacts::{
    SdfBrickArtifact, TableArtifact, VolumeFieldArtifact, VolumeFieldMeta, WaveFieldArtifact,
    encode_rgb_png,
};
use lam_render::{
    ColorMap, SdfRaymarchRenderer, SdfRenderMode, SdfRenderOptions, SdfRenderSession, SliceAxis,
    SliceRenderOptions, WaveRenderOptions, encode_rgb_jpeg, render_volume_slice_rgb,
    render_wave_field_rgb,
};
use lam_rt::{Backend, Runtime};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::sequence::{DiscoveredFrame, discover_sequence_frames, read_wave_meta_max_abs};

pub const SERVE_GUIDE_MD: &str = r#"# Remote HTML & Live-Run Viewer (`lamx serve` & `--serve`)

Starts a lightweight, zero-dependency HTTP + Server-Sent Events (SSE) visual server for Tailscale
or remote SSH inspection of both finished artifacts and live unsteady CFD / `@grad` optimization runs.

## Standalone Commands

```bash
# Serve a live CFD snapshots directory or workflow output directory on loopback (SSH tunnel)
lamx serve /tmp/study/snaps --brick /tmp/study/wigley.sdf
# On your laptop: ssh -L 8765:localhost:8765 remote-host  ->  http://localhost:8765

# Bind directly to your Tailscale IPv4 address (Tailnet-only, prints MagicDNS URL)
lamx serve /tmp/study/snaps --brick /tmp/study/wigley.sdf --tailscale --port 8765

# Side-by-side 3D comparison of baseline vs @grad-optimized hull (synchronized orbit camera)
lamx serve baseline.sdf --compare optimized.sdf --tailscale

# Inspect a single artifact directly (.sdf, .field.json, .wave.json, .table.json, or .png)
lamx serve hull.sdf --tailscale
lamx serve tank.field.json --tailscale
lamx serve drag_polar.table.json --port 8080
```

## In-Process Live Runs (`--serve`, zero disk snapshot overhead)

```bash
# Stream 2-DOF wave-tank frames, forces & slices directly from memory over Tailscale
lamx seakeeping tank --brick hull.sdf --stretched --free-heave-pitch --steps 400 --frame-every 4 \
  --serve --serve-tailscale --serve-hold

# Stream live @grad hull shape optimization (baseline vs morphed hull + adjoint heatmap + drag curve)
lamx hullwave opt hull.sdf --speed 1.8 --free-2dof --max-iters 12 \
  --serve --serve-tailscale --serve-hold

# Stream a multi-step workflow.toml live as each step produces bricks, fields, waves & tables
lamx run study.workflow.toml --serve --serve-tailscale --serve-hold
```

## Capabilities
- **Interactive 3D SDF + dynamic wave orbit:** cached GPU/CPU `SdfRenderSession` with progressive
  half-resolution JPEG drag + full-resolution settle, camera presets, waterlines, and PNG export.
- **Side-by-side hull comparison & `@grad` adjoint mode:** synchronized dual-viewport 3D comparison
  plus live surface sensitivity heatmaps (`mode=adjoint`) with auto-normalized scale.
- **Smooth prefetch playback & linked plot playhead:** FPS selector (`5..30 fps`) with lookahead
  frame cache, live `Fx`/`Fz`/`My`/`CFL` + heave/pitch telemetry plots, and click-to-jump playhead.
"#;

const SERVE_UI_HTML: &str = include_str!("serve_ui.html");
const DEFAULT_PORT: u16 = 8765;
const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_ACTIVE_CONNS: usize = 64;
const MAX_SSE_CONNS: usize = 16;
/// Bounded sliding window of full 3D volume fields kept in RAM during in-process `--serve` runs.
const MAX_LIVE_VOLUME_FIELDS: usize = 16;
/// Maximum cached GPU/CPU `SdfRenderSession`s kept simultaneously (supports fast Compare mode).
const MAX_CACHED_BRICK_SESSIONS: usize = 4;

struct AtomicCounterGuard<'a> {
    counter: &'a AtomicUsize,
}

impl<'a> AtomicCounterGuard<'a> {
    fn try_acquire(counter: &'a AtomicUsize, limit: usize) -> Option<Self> {
        let mut cur = counter.load(Ordering::Relaxed);
        loop {
            if cur >= limit {
                return None;
            }
            match counter.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(Self { counter }),
                Err(actual) => cur = actual,
            }
        }
    }
}

impl Drop for AtomicCounterGuard<'_> {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Clone, Debug)]
pub struct ServeOptions {
    pub path: PathBuf,
    pub bind: Option<String>,
    pub port: Option<u16>,
    pub tailscale: bool,
    pub brick: Option<PathBuf>,
    pub compare: Option<PathBuf>,
    pub adjoint: Option<PathBuf>,
    pub poll_ms: u64,
    pub quality: u8,
    pub title: Option<String>,
    pub backend: Backend,
}

#[derive(Clone, Debug)]
pub struct LiveServeConfig {
    pub bind: Option<String>,
    pub port: Option<u16>,
    pub tailscale: bool,
    pub quality: u8,
    pub title: String,
    pub backend: Backend,
    pub hold: bool,
    pub json_mode: bool,
}

/// Optional standalone `@grad` adjoint sensitivity JSON file (`--adjoint`).
#[derive(Clone, Debug, Deserialize)]
struct AdjointFileDto {
    #[serde(default)]
    d_pool: Vec<f32>,
    d_coarse: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FileStamp {
    modified_ns: u128,
    len: u64,
}

fn file_stamp(path: &Path) -> Option<FileStamp> {
    let meta = fs::metadata(path).ok()?;
    let modified_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Some(FileStamp {
        modified_ns,
        len: meta.len(),
    })
}

#[inline]
fn finite_or_zero(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn finite_opt(v: Option<f64>) -> Option<f64> {
    v.filter(|x| x.is_finite())
}

#[derive(Clone, Debug, Serialize)]
struct RunStatusDto {
    status: String,
    label: String,
    step: usize,
    total_steps: Option<usize>,
}

impl Default for RunStatusDto {
    fn default() -> Self {
        Self {
            status: "idle".to_string(),
            label: "Watching disk".to_string(),
            step: 0,
            total_steps: None,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
struct FrameSummaryDto {
    index: usize,
    step: usize,
    t_s: f64,
    z_ref: f64,
    cg: [f64; 3],
    pitch_rad: f64,
    pitch_deg: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    fx_n: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fz_n: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    my_nm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_co: Option<f64>,
    has_field: bool,
    has_wave: bool,
}

#[derive(Clone, Debug, Serialize)]
struct FieldInfoDto {
    name: String,
    dims: [usize; 3],
    domain_min: [f64; 3],
    domain_max: [f64; 3],
    scalars: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
struct TableSummaryDto {
    name: String,
    title: String,
    columns: Vec<String>,
    units: Vec<String>,
    row_count: usize,
}

#[derive(Clone, Debug, Serialize)]
struct ImageSummaryDto {
    name: String,
    size_bytes: u64,
    version: u64,
}

#[derive(Clone, Debug, Serialize)]
struct PoseHistoryDto {
    steps: Vec<usize>,
    t_s: Vec<f64>,
    heave_m: Vec<f64>,
    pitch_deg: Vec<f64>,
}

#[derive(Clone, Debug, Serialize)]
struct TelemetryHistoryDto {
    steps: Vec<usize>,
    t_s: Vec<f64>,
    heave_m: Vec<f64>,
    pitch_deg: Vec<f64>,
    fx_n: Vec<Option<f64>>,
    fz_n: Vec<Option<f64>>,
    my_nm: Vec<Option<f64>>,
    max_co: Vec<Option<f64>>,
    has_forces: bool,
}

#[derive(Clone, Debug, Serialize)]
struct PublicStateDto {
    title: String,
    root: String,
    backend: String,
    device_name: String,
    generation: u64,
    default_quality: u8,
    run_status: RunStatusDto,
    has_brick: bool,
    brick_name: Option<String>,
    bricks: Vec<String>,
    has_adjoint: bool,
    adjoint_bricks: Vec<String>,
    wave_max_amp_ref: Option<f64>,
    frames: Vec<FrameSummaryDto>,
    latest_field_info: Option<FieldInfoDto>,
    standalone_fields: Vec<FieldInfoDto>,
    standalone_waves: Vec<String>,
    tables: Vec<TableSummaryDto>,
    images: Vec<ImageSummaryDto>,
    pose_history: Option<PoseHistoryDto>,
    telemetry_history: Option<TelemetryHistoryDto>,
}

/// In-memory frame payload pushed by live solver runs (`--serve`).
pub struct LiveFrameInput {
    pub step: usize,
    pub t_s: f64,
    pub z_ref: f64,
    pub cg: [f64; 3],
    pub pitch_rad: f64,
    pub fx_n: Option<f64>,
    pub fz_n: Option<f64>,
    pub my_nm: Option<f64>,
    pub max_co: Option<f64>,
    pub field: Option<VolumeFieldArtifact>,
    pub wave: Option<WaveFieldArtifact>,
}

struct LiveFrameStored {
    step: usize,
    t_s: f64,
    z_ref: f64,
    cg: [f64; 3],
    pitch_rad: f64,
    fx_n: Option<f64>,
    fz_n: Option<f64>,
    my_nm: Option<f64>,
    max_co: Option<f64>,
    field: Option<Arc<VolumeFieldArtifact>>,
    field_info: Option<FieldInfoDto>,
    wave: Option<(u64, Arc<WaveFieldArtifact>)>,
}

struct LiveBrickStored {
    version: u64,
    brick: Arc<SdfBrickArtifact>,
    adjoint: Option<(u64, Arc<(Vec<f32>, Vec<f32>)>, f64)>,
}

#[derive(Default)]
struct LiveOverlay {
    active: bool,
    next_ver: u64,
    run_status: RunStatusDto,
    bricks: BTreeMap<String, LiveBrickStored>,
    brick_order: Vec<String>,
    frames: Vec<LiveFrameStored>,
    wave_max_amp_ref: Option<f64>,
    standalone_fields: BTreeMap<String, (FieldInfoDto, Arc<VolumeFieldArtifact>)>,
    standalone_waves: BTreeMap<String, (u64, Arc<WaveFieldArtifact>)>,
    tables: BTreeMap<String, TableArtifact>,
}

impl LiveOverlay {
    fn bump_ver(&mut self) -> u64 {
        self.next_ver += 1;
        self.next_ver
    }
}

struct DiscoveredWorkspace {
    bricks: BTreeMap<String, PathBuf>,
    brick_order: Vec<String>,
    adjoint_path: Option<PathBuf>,
    frames: Vec<DiscoveredFrame>,
    wave_max_amp_ref: Option<f64>,
    standalone_fields: BTreeMap<String, PathBuf>,
    standalone_waves: BTreeMap<String, PathBuf>,
    tables: BTreeMap<String, PathBuf>,
    images: BTreeMap<String, PathBuf>,
    fingerprint: String,
    public: PublicStateDto,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SourceKey {
    Disk(PathBuf, FileStamp),
    Memory(u64),
}

struct CachedBrickSession {
    brick_key: SourceKey,
    adjoint_key: Option<SourceKey>,
    /// Reference gradient magnitude mapping to `±1.0` in `sdf_raymarch.lam` (`adjVal / adjScale`).
    adjoint_ref_mag: f64,
    wave_key: Option<SourceKey>,
    last_used: u64,
    session: SdfRenderSession,
}

struct RenderEngine {
    rt: Runtime,
    sdf_renderer: Option<SdfRaymarchRenderer>,
    sdf_sessions: BTreeMap<String, CachedBrickSession>,
    use_tick: u64,
    cached_disk_adjoint: Option<(PathBuf, FileStamp, Arc<(Vec<f32>, Vec<f32>)>, f64)>,
    cached_field: Option<(PathBuf, FileStamp, VolumeFieldArtifact)>,
    cached_wave: Option<(PathBuf, FileStamp, WaveFieldArtifact)>,
}

fn resolve_brick_json_path(path: &Path) -> PathBuf {
    let base = SdfBrickArtifact::resolve_base_path(path);
    PathBuf::from(format!("{}.json", base.to_string_lossy()))
}

/// Returns the reference gradient magnitude (`max_abs`) mapping to `±1.0` in
/// `lam_sdf_brick/sdf_raymarch.lam` (`val adjNorm = (adjVal / adjScale.max(1e-12)).clamp(-1, 1)`).
fn compute_adjoint_ref_mag(d_pool: &[f32], d_coarse: &[f32]) -> f64 {
    let mut max_abs = 0.0_f32;
    for &v in d_pool.iter().chain(d_coarse.iter()) {
        if v.is_finite() {
            max_abs = max_abs.max(v.abs());
        }
    }
    if max_abs > 1.0e-12 {
        (max_abs as f64).clamp(1.0e-9, 1.0e9)
    } else {
        1.0
    }
}

enum BrickInput {
    Disk(PathBuf),
    Memory {
        version: u64,
        brick: Arc<SdfBrickArtifact>,
    },
}

enum AdjointInput {
    None,
    Disk(PathBuf),
    Memory {
        version: u64,
        buffers: Arc<(Vec<f32>, Vec<f32>)>,
        ref_mag: f64,
    },
}

enum WaveInput {
    None,
    Disk(PathBuf),
    Memory {
        version: u64,
        wave: Arc<WaveFieldArtifact>,
    },
}

impl RenderEngine {
    fn new(rt: Runtime) -> Self {
        Self {
            rt,
            sdf_renderer: None,
            sdf_sessions: BTreeMap::new(),
            use_tick: 0,
            cached_disk_adjoint: None,
            cached_field: None,
            cached_wave: None,
        }
    }

    fn load_field_cached(&mut self, path: &Path) -> Result<&VolumeFieldArtifact, String> {
        let stamp = file_stamp(path)
            .ok_or_else(|| format!("field file no longer accessible: {}", path.display()))?;
        let needs_load = match &self.cached_field {
            Some((p, s, _)) => p != path || s != &stamp,
            None => true,
        };
        if needs_load {
            let vf = VolumeFieldArtifact::read_laminate(path)?;
            self.cached_field = Some((path.to_path_buf(), stamp, vf));
        }
        Ok(&self.cached_field.as_ref().unwrap().2)
    }

    fn load_wave_cached(&mut self, path: &Path) -> Result<WaveFieldArtifact, String> {
        let stamp = file_stamp(path)
            .ok_or_else(|| format!("wave file no longer accessible: {}", path.display()))?;
        let needs_load = match &self.cached_wave {
            Some((p, s, _)) => p != path || s != &stamp,
            None => true,
        };
        if needs_load {
            let wf = WaveFieldArtifact::read_laminate(path)?;
            self.cached_wave = Some((path.to_path_buf(), stamp, wf));
        }
        Ok(self.cached_wave.as_ref().unwrap().2.clone())
    }

    fn load_disk_adjoint_cached(
        &mut self,
        path: &Path,
    ) -> Result<(FileStamp, Arc<(Vec<f32>, Vec<f32>)>, f64), String> {
        let stamp = file_stamp(path)
            .ok_or_else(|| format!("adjoint file not accessible: {}", path.display()))?;
        let needs_load = match &self.cached_disk_adjoint {
            Some((p, s, _, _)) => p != path || s != &stamp,
            None => true,
        };
        if needs_load {
            let raw = fs::read_to_string(path)
                .map_err(|e| format!("read adjoint {}: {e}", path.display()))?;
            let dto: AdjointFileDto = serde_json::from_str(&raw)
                .map_err(|e| format!("invalid adjoint JSON {}: {e}", path.display()))?;
            let ref_mag = compute_adjoint_ref_mag(&dto.d_pool, &dto.d_coarse);
            let arc = Arc::new((dto.d_pool, dto.d_coarse));
            self.cached_disk_adjoint = Some((path.to_path_buf(), stamp.clone(), arc, ref_mag));
        }
        let (_, st, arc, ref_mag) = self.cached_disk_adjoint.as_ref().unwrap();
        Ok((st.clone(), Arc::clone(arc), *ref_mag))
    }

    fn render_sdf_rgb(
        &mut self,
        cache_name: &str,
        brick_input: BrickInput,
        adjoint_input: AdjointInput,
        wave_input: WaveInput,
        opts: &mut SdfRenderOptions,
        adj_gain: f64,
    ) -> Result<Vec<u8>, String> {
        if self.sdf_renderer.is_none() {
            self.sdf_renderer = Some(SdfRaymarchRenderer::new(&self.rt)?);
        }
        self.use_tick += 1;
        let tick = self.use_tick;

        // 1. Resolve brick source key & upload if missing or changed.
        let brick_key = match &brick_input {
            BrickInput::Disk(p) => {
                let st = file_stamp(p)
                    .ok_or_else(|| format!("SDF brick not accessible: {}", p.display()))?;
                SourceKey::Disk(p.clone(), st)
            }
            BrickInput::Memory { version, .. } => SourceKey::Memory(*version),
        };
        let needs_brick = self
            .sdf_sessions
            .get(cache_name)
            .is_none_or(|c| c.brick_key != brick_key);

        if needs_brick {
            let brick_loaded: Arc<SdfBrickArtifact> = match brick_input {
                BrickInput::Disk(p) => Arc::new(SdfBrickArtifact::read_laminate(&p)?),
                BrickInput::Memory { brick, .. } => brick,
            };
            let renderer = self.sdf_renderer.as_ref().unwrap();
            let session = renderer.create_session(&brick_loaded, None)?;
            if self.sdf_sessions.len() >= MAX_CACHED_BRICK_SESSIONS
                && !self.sdf_sessions.contains_key(cache_name)
                && let Some(evict_key) = self
                    .sdf_sessions
                    .iter()
                    .min_by_key(|(_, v)| v.last_used)
                    .map(|(k, _)| k.clone())
            {
                self.sdf_sessions.remove(&evict_key);
            }
            self.sdf_sessions.insert(
                cache_name.to_string(),
                CachedBrickSession {
                    brick_key,
                    adjoint_key: None,
                    adjoint_ref_mag: 1.0,
                    wave_key: None,
                    last_used: tick,
                    session,
                },
            );
        }

        // 2. Resolve adjoint buffers before mutably borrowing cached session.
        let adj_resolved: Option<(SourceKey, Arc<(Vec<f32>, Vec<f32>)>, f64)> = match adjoint_input
        {
            AdjointInput::None => None,
            AdjointInput::Disk(p) => {
                let (st, arc, rm) = self.load_disk_adjoint_cached(&p)?;
                Some((SourceKey::Disk(p, st), arc, rm))
            }
            AdjointInput::Memory {
                version,
                buffers,
                ref_mag,
            } => Some((SourceKey::Memory(version), buffers, ref_mag)),
        };

        // 3. Resolve wave field outside session borrow if changed.
        let cur_wave_key = self
            .sdf_sessions
            .get(cache_name)
            .and_then(|c| c.wave_key.clone());
        let wave_update: Option<Option<(SourceKey, WaveFieldArtifact)>> = match wave_input {
            WaveInput::None => cur_wave_key.map(|_| None),
            WaveInput::Disk(p) => {
                let st = file_stamp(&p)
                    .ok_or_else(|| format!("wave file not accessible: {}", p.display()))?;
                let key = SourceKey::Disk(p.clone(), st);
                if cur_wave_key.as_ref() != Some(&key) {
                    let wf = self.load_wave_cached(&p)?;
                    Some(Some((key, wf)))
                } else {
                    None
                }
            }
            WaveInput::Memory { version, wave } => {
                let key = SourceKey::Memory(version);
                if cur_wave_key.as_ref() != Some(&key) {
                    Some(Some((key, (*wave).clone())))
                } else {
                    None
                }
            }
        };

        let renderer = self.sdf_renderer.as_ref().unwrap();
        let entry = self.sdf_sessions.get_mut(cache_name).unwrap();
        entry.last_used = tick;

        match adj_resolved {
            Some((akey, abufs, ref_mag))
                if entry.session.adjoint_matches(abufs.0.len(), abufs.1.len()) =>
            {
                if entry.adjoint_key.as_ref() != Some(&akey) {
                    entry
                        .session
                        .set_adjoint(renderer, Some((&abufs.0, &abufs.1)))?;
                    entry.adjoint_key = Some(akey);
                    entry.adjoint_ref_mag = ref_mag;
                }
            }
            _ => {
                // Either no adjoint or buffer sizes do not match this brick (e.g. a `--compare`
                // brick with different voxel dimensions): clear adjoint rather than rendering
                // corrupted strides.
                if entry.adjoint_key.is_some() {
                    entry.session.set_adjoint(renderer, None)?;
                    entry.adjoint_key = None;
                    entry.adjoint_ref_mag = 1.0;
                }
            }
        }

        if let Some(upd) = wave_update {
            match upd {
                Some((wkey, wf)) => {
                    entry.session.set_wave(renderer, Some(&wf))?;
                    entry.wave_key = Some(wkey);
                }
                None => {
                    entry.session.set_wave(renderer, None)?;
                    entry.wave_key = None;
                }
            }
        }

        // Shader divides by `adjScale` (`adjVal / adjScale`), so higher user gain divides `ref_mag`.
        if opts.mode == SdfRenderMode::Adjoint {
            opts.adj_scale = (entry.adjoint_ref_mag / adj_gain.max(1.0e-3)).clamp(1.0e-12, 1.0e9);
        }

        entry.session.render_rgb(renderer, opts)
    }
}

struct SharedServer {
    opts: ServeOptions,
    backend_name: String,
    device_name: String,
    workspace: RwLock<DiscoveredWorkspace>,
    live: RwLock<LiveOverlay>,
    engine: Mutex<RenderEngine>,
    gen_notify: (Mutex<u64>, Condvar),
    active_conns: AtomicUsize,
    active_sse: AtomicUsize,
    shutdown: AtomicBool,
}

impl SharedServer {
    fn bump_generation(&self) {
        let (lock, cvar) = &self.gen_notify;
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        *g += 1;
        cvar.notify_all();
    }

    fn refresh_disk(&self) {
        let prev_gen = *self
            .gen_notify
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let next = scan_workspace(
            &self.opts,
            &self.backend_name,
            &self.device_name,
            prev_gen + 1,
        );
        let changed = {
            let cur = self.workspace.read().unwrap_or_else(|e| e.into_inner());
            cur.fingerprint != next.fingerprint
        };
        if changed {
            {
                let mut cur = self.workspace.write().unwrap_or_else(|e| e.into_inner());
                *cur = next;
            }
            self.bump_generation();
        }
    }

    fn public_state_with_gen(&self) -> (u64, String) {
        let live = self.live.read().unwrap_or_else(|e| e.into_inner());
        let ws = self.workspace.read().unwrap_or_else(|e| e.into_inner());
        let generation = *self
            .gen_notify
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dto = if live.active {
            build_live_public_state(
                &self.opts,
                &self.backend_name,
                &self.device_name,
                generation,
                &live,
                &ws,
            )
        } else {
            let mut p = ws.public.clone();
            p.generation = generation;
            p
        };
        let json = serde_json::to_string(&dto).unwrap_or_else(|_| "{}".to_string());
        (generation, json)
    }

    fn public_state_json(&self) -> String {
        self.public_state_with_gen().1
    }
}

fn field_info_from_artifact(name: String, vf: &VolumeFieldArtifact) -> FieldInfoDto {
    let xmin = vf.xs.first().copied().unwrap_or(0.0);
    let xmax = vf.xs.last().copied().unwrap_or(1.0);
    let ymin = vf.ys.first().copied().unwrap_or(0.0);
    let ymax = vf.ys.last().copied().unwrap_or(1.0);
    let zmin = vf.zs.first().copied().unwrap_or(0.0);
    let zmax = vf.zs.last().copied().unwrap_or(1.0);
    FieldInfoDto {
        name,
        dims: [vf.xs.len(), vf.ys.len(), vf.zs.len()],
        domain_min: [xmin, ymin, zmin],
        domain_max: [xmax, ymax, zmax],
        scalars: vf.scalars.keys().cloned().collect(),
    }
}

fn build_telemetry_and_pose(
    frames: &[FrameSummaryDto],
) -> (Option<PoseHistoryDto>, Option<TelemetryHistoryDto>) {
    if frames.len() < 2 {
        return (None, None);
    }
    let steps: Vec<usize> = frames.iter().map(|f| f.step).collect();
    let t_s: Vec<f64> = frames.iter().map(|f| f.t_s).collect();
    let heave_m: Vec<f64> = frames.iter().map(|f| f.cg[2]).collect();
    let pitch_deg: Vec<f64> = frames.iter().map(|f| f.pitch_deg).collect();
    let fx_n: Vec<Option<f64>> = frames.iter().map(|f| finite_opt(f.fx_n)).collect();
    let fz_n: Vec<Option<f64>> = frames.iter().map(|f| finite_opt(f.fz_n)).collect();
    let my_nm: Vec<Option<f64>> = frames.iter().map(|f| finite_opt(f.my_nm)).collect();
    let max_co: Vec<Option<f64>> = frames.iter().map(|f| finite_opt(f.max_co)).collect();
    let has_forces = fx_n.iter().any(Option::is_some)
        || fz_n.iter().any(Option::is_some)
        || my_nm.iter().any(Option::is_some);
    let pose = PoseHistoryDto {
        steps: steps.clone(),
        t_s: t_s.clone(),
        heave_m: heave_m.clone(),
        pitch_deg: pitch_deg.clone(),
    };
    let tele = TelemetryHistoryDto {
        steps,
        t_s,
        heave_m,
        pitch_deg,
        fx_n,
        fz_n,
        my_nm,
        max_co,
        has_forces,
    };
    (Some(pose), Some(tele))
}

fn build_live_public_state(
    opts: &ServeOptions,
    backend_name: &str,
    device_name: &str,
    generation: u64,
    live: &LiveOverlay,
    ws: &DiscoveredWorkspace,
) -> PublicStateDto {
    let bricks = live.brick_order.clone();
    let adjoint_bricks: Vec<String> = live
        .brick_order
        .iter()
        .filter(|name| live.bricks.get(*name).is_some_and(|b| b.adjoint.is_some()))
        .cloned()
        .collect();
    let frames: Vec<FrameSummaryDto> = live
        .frames
        .iter()
        .enumerate()
        .map(|(index, f)| {
            let pitch_rad = finite_or_zero(f.pitch_rad);
            FrameSummaryDto {
                index,
                step: f.step,
                t_s: finite_or_zero(f.t_s),
                z_ref: finite_or_zero(f.z_ref),
                cg: [
                    finite_or_zero(f.cg[0]),
                    finite_or_zero(f.cg[1]),
                    finite_or_zero(f.cg[2]),
                ],
                pitch_rad,
                pitch_deg: pitch_rad.to_degrees(),
                fx_n: finite_opt(f.fx_n),
                fz_n: finite_opt(f.fz_n),
                my_nm: finite_opt(f.my_nm),
                max_co: finite_opt(f.max_co),
                has_field: f.field.is_some(),
                has_wave: f.wave.is_some(),
            }
        })
        .collect();
    let latest_field_info = live.frames.iter().rev().find_map(|f| f.field_info.clone());
    let standalone_fields: Vec<FieldInfoDto> = live
        .standalone_fields
        .values()
        .map(|(info, _)| info.clone())
        .collect();
    let standalone_waves: Vec<String> = live.standalone_waves.keys().cloned().collect();
    let tables: Vec<TableSummaryDto> = live
        .tables
        .iter()
        .map(|(name, t)| TableSummaryDto {
            name: name.clone(),
            title: t.title.clone(),
            columns: t.columns.clone(),
            units: t.units.clone(),
            row_count: t.rows.len(),
        })
        .collect();
    let (pose_history, telemetry_history) = build_telemetry_and_pose(&frames);

    PublicStateDto {
        title: opts.title.clone().unwrap_or_else(|| "lamx live".to_string()),
        root: "in-memory live stream".to_string(),
        backend: backend_name.to_string(),
        device_name: device_name.to_string(),
        generation,
        default_quality: opts.quality,
        run_status: live.run_status.clone(),
        has_brick: !bricks.is_empty(),
        brick_name: bricks.first().cloned(),
        bricks,
        has_adjoint: !adjoint_bricks.is_empty(),
        adjoint_bricks,
        wave_max_amp_ref: live.wave_max_amp_ref,
        frames,
        latest_field_info,
        standalone_fields,
        standalone_waves,
        tables,
        images: ws.public.images.clone(),
        pose_history,
        telemetry_history,
    }
}

/// Running handle for an embedded `lamx serve` HTTP/SSE server.
pub struct ServeHandle {
    addr: SocketAddr,
    tailscale_dns: Option<String>,
    tailscale_ip: Option<Ipv4Addr>,
    shared: Arc<SharedServer>,
    watcher_thread: Option<JoinHandle<()>>,
    accept_thread: Option<JoinHandle<()>>,
}

impl ServeHandle {
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn tailscale_dns(&self) -> Option<&str> {
        self.tailscale_dns.as_deref()
    }

    pub fn tailscale_ip(&self) -> Option<Ipv4Addr> {
        self.tailscale_ip
    }

    pub fn backend_name(&self) -> &str {
        &self.shared.backend_name
    }

    pub fn device_name(&self) -> &str {
        &self.shared.device_name
    }

    pub fn primary_url(&self) -> String {
        let port = self.addr.port();
        if let Some(dns) = self.tailscale_dns() {
            format!("http://{dns}:{port}")
        } else if let Some(ip) = self.tailscale_ip() {
            format!("http://{ip}:{port}")
        } else {
            format!("http://{}", self.addr)
        }
    }

    /// Signals shutdown and joins background threads.
    pub fn shutdown(&mut self) {
        if self.shared.shutdown.swap(true, Ordering::SeqCst) {
            return;
        }
        let (_, cvar) = &self.shared.gen_notify;
        cvar.notify_all();
        // Wake the accept loop by poking the bound socket (supporting both IPv4 and IPv6).
        let connect_addr = match self.addr.ip() {
            IpAddr::V4(v4) if v4.is_unspecified() => {
                SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), self.addr.port())
            }
            IpAddr::V6(v6) if v6.is_unspecified() => {
                SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), self.addr.port())
            }
            _ => self.addr,
        };
        let _ = TcpStream::connect_timeout(&connect_addr, Duration::from_millis(200));
        if let Some(h) = self.accept_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.watcher_thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for ServeHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// In-process live viewer session attached to a running solver or workflow (`--serve`).
pub struct LiveServeSession {
    handle: ServeHandle,
    hold: bool,
    json_mode: bool,
}

impl LiveServeSession {
    pub fn start(cfg: LiveServeConfig) -> Result<Self, String> {
        let opts = ServeOptions {
            path: PathBuf::new(),
            bind: cfg.bind,
            port: cfg.port,
            tailscale: cfg.tailscale,
            brick: None,
            compare: None,
            adjoint: None,
            poll_ms: 500,
            quality: cfg.quality,
            title: Some(cfg.title.clone()),
            backend: cfg.backend,
        };
        let handle = start_server_internal(opts, true)?;
        {
            let mut live = handle
                .shared
                .live
                .write()
                .unwrap_or_else(|e| e.into_inner());
            live.active = true;
            live.run_status = RunStatusDto {
                status: "running".to_string(),
                label: cfg.title,
                step: 0,
                total_steps: None,
            };
        }
        handle.shared.bump_generation();

        let port = handle.addr().port();
        if !cfg.json_mode {
            eprintln!("lamx --serve — live in-memory HTML + SSE viewer");
            eprintln!("  Backend  : {} ({})", handle.backend_name(), handle.device_name());
            if let Some(dns) = handle.tailscale_dns() {
                eprintln!("  Tailscale: http://{dns}:{port}");
            }
            if let Some(ip) = handle.tailscale_ip() {
                eprintln!("  TailnetIP: http://{ip}:{port}");
            }
            if handle.addr().ip().is_loopback() {
                eprintln!("  Local    : http://127.0.0.1:{port}");
                eprintln!("  SSH tip  : ssh -L {port}:localhost:{port} <remote-host>");
            }
        } else {
            eprintln!(
                "{}",
                json!({
                    "live_serve_bind": handle.addr().to_string(),
                    "live_serve_url": handle.primary_url(),
                })
            );
        }

        Ok(Self {
            handle,
            hold: cfg.hold,
            json_mode: cfg.json_mode,
        })
    }

    pub fn url(&self) -> String {
        self.handle.primary_url()
    }

    pub fn set_status(
        &self,
        status: &str,
        label: impl Into<String>,
        step: usize,
        total_steps: Option<usize>,
    ) {
        {
            let mut live = self
                .handle
                .shared
                .live
                .write()
                .unwrap_or_else(|e| e.into_inner());
            live.run_status = RunStatusDto {
                status: status.to_string(),
                label: label.into(),
                step,
                total_steps,
            };
        }
        self.handle.shared.bump_generation();
    }

    pub fn set_brick(
        &self,
        name: impl Into<String>,
        brick: SdfBrickArtifact,
        adjoint: Option<(Vec<f32>, Vec<f32>)>,
    ) {
        let name = name.into();
        {
            let mut live = self
                .handle
                .shared
                .live
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let bver = live.bump_ver();
            let adj_stored = adjoint.and_then(|(dp, dc)| {
                // Allow coarse-only bricks (`dp.is_empty()`) as long as `dc` matches `brick.coarse`.
                let coarse_ok = !dc.is_empty() && dc.len() == brick.coarse.len();
                let pool_ok = if brick.pool.is_empty() {
                    dp.is_empty() || dp.len() == 1
                } else {
                    dp.len() == brick.pool.len()
                };
                if coarse_ok && pool_ok {
                    let aver = live.bump_ver();
                    let ref_mag = compute_adjoint_ref_mag(&dp, &dc);
                    Some((aver, Arc::new((dp, dc)), ref_mag))
                } else {
                    None
                }
            });
            if !live.brick_order.contains(&name) {
                live.brick_order.push(name.clone());
            }
            live.bricks.insert(
                name,
                LiveBrickStored {
                    version: bver,
                    brick: Arc::new(brick),
                    adjoint: adj_stored,
                },
            );
        }
        self.handle.shared.bump_generation();
    }

    pub fn set_wave(&self, name: impl Into<String>, wave: WaveFieldArtifact) {
        let name = name.into();
        {
            let mut live = self
                .handle
                .shared
                .live
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let wver = live.bump_ver();
            let amp = wave.max_abs_eta() as f64;
            if amp > 1.0e-7 && amp.is_finite() {
                live.wave_max_amp_ref = Some(live.wave_max_amp_ref.unwrap_or(0.0).max(amp));
            }
            live.standalone_waves.insert(name, (wver, Arc::new(wave)));
        }
        self.handle.shared.bump_generation();
    }

    pub fn set_field(&self, name: impl Into<String>, field: VolumeFieldArtifact) {
        let name = name.into();
        let info = field_info_from_artifact(name.clone(), &field);
        {
            let mut live = self
                .handle
                .shared
                .live
                .write()
                .unwrap_or_else(|e| e.into_inner());
            live.standalone_fields
                .insert(name, (info, Arc::new(field)));
        }
        self.handle.shared.bump_generation();
    }

    pub fn set_table(&self, name: impl Into<String>, table: TableArtifact) {
        {
            let mut live = self
                .handle
                .shared
                .live
                .write()
                .unwrap_or_else(|e| e.into_inner());
            live.tables.insert(name.into(), table);
        }
        self.handle.shared.bump_generation();
    }

    pub fn push_frame(&self, frame: LiveFrameInput) {
        {
            let mut live = self
                .handle
                .shared
                .live
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let field_info = frame
                .field
                .as_ref()
                .map(|vf| field_info_from_artifact(format!("step_{:05}", frame.step), vf));
            let wave_stored = frame.wave.map(|wf| {
                let amp = wf.max_abs_eta() as f64;
                if amp > 1.0e-7 && amp.is_finite() {
                    live.wave_max_amp_ref = Some(live.wave_max_amp_ref.unwrap_or(0.0).max(amp));
                }
                let ver = live.bump_ver();
                (ver, Arc::new(wf))
            });
            live.frames.push(LiveFrameStored {
                step: frame.step,
                t_s: finite_or_zero(frame.t_s),
                z_ref: finite_or_zero(frame.z_ref),
                cg: [
                    finite_or_zero(frame.cg[0]),
                    finite_or_zero(frame.cg[1]),
                    finite_or_zero(frame.cg[2]),
                ],
                pitch_rad: finite_or_zero(frame.pitch_rad),
                fx_n: finite_opt(frame.fx_n),
                fz_n: finite_opt(frame.fz_n),
                my_nm: finite_opt(frame.my_nm),
                max_co: finite_opt(frame.max_co),
                field: frame.field.map(Arc::new),
                field_info,
                wave: wave_stored,
            });
            let n = live.frames.len();
            if n > MAX_LIVE_VOLUME_FIELDS {
                for f in &mut live.frames[..n - MAX_LIVE_VOLUME_FIELDS] {
                    f.field = None;
                }
            }
            live.run_status.step = frame.step;
        }
        self.handle.shared.bump_generation();
    }

    fn finish_with_status(mut self, status: &str, label: String) {
        {
            let mut live = self
                .handle
                .shared
                .live
                .write()
                .unwrap_or_else(|e| e.into_inner());
            live.run_status.status = status.to_string();
            live.run_status.label = label.clone();
        }
        self.handle.shared.bump_generation();
        if self.hold {
            if self.json_mode {
                eprintln!(
                    "{}",
                    json!({
                        "live_serve_status": status,
                        "live_serve_label": label,
                        "live_serve_url": self.url(),
                        "holding": true,
                    })
                );
            } else {
                eprintln!(
                    "Run {status} ({label}) — keeping viewer open at {} (Press Ctrl-C to stop).",
                    self.url()
                );
            }
            loop {
                thread::sleep(Duration::from_secs(3600));
            }
        }
        self.handle.shutdown();
    }

    pub fn finish(self, label: impl Into<String>) {
        self.finish_with_status("complete", label.into());
    }

    pub fn finish_err(self, err: &str) {
        self.finish_with_status("failed", err.to_string());
    }
}

// ============================================================================
// Tailscale & Network Binding Helpers
// ============================================================================

fn run_tailscale_cmd(args: &[&str]) -> Result<std::process::Output, String> {
    const CANDIDATES: &[&str] = &[
        "tailscale",
        "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
        "/opt/homebrew/bin/tailscale",
        "/usr/local/bin/tailscale",
    ];
    let mut last_err: Option<String> = None;
    for &bin in CANDIDATES {
        if bin.starts_with('/') && !Path::new(bin).is_file() {
            continue;
        }
        match Command::new(bin).args(args).output() {
            Ok(out) => return Ok(out),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                last_err = Some(e.to_string());
                continue;
            }
            Err(e) => {
                return Err(format!(
                    "failed to invoke `{bin} {}` ({e}); ensure Tailscale is running or pass `--bind <ip>:<port>`",
                    args.join(" ")
                ));
            }
        }
    }
    Err(format!(
        "could not find `tailscale` CLI on $PATH or standard macOS locations ({}); ensure Tailscale is installed or pass `--bind <ip>:<port>`",
        last_err.unwrap_or_else(|| "not found".to_string())
    ))
}

fn detect_tailscale_ipv4() -> Result<Ipv4Addr, String> {
    let out = run_tailscale_cmd(&["ip", "-4"])?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "`tailscale ip -4` exited with {}: {}",
            out.status,
            stderr.trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    for line in stdout.lines() {
        let trimmed = line.trim();
        if let Ok(ip) = trimmed.parse::<Ipv4Addr>() {
            return Ok(ip);
        }
    }
    Err(format!(
        "could not parse IPv4 address from `tailscale ip -4` output: `{}`",
        stdout.trim()
    ))
}

fn detect_tailscale_dns_name() -> Option<String> {
    let out = run_tailscale_cmd(&["status", "--json"]).ok()?;
    if !out.status.success() {
        return None;
    }
    let val: Value = serde_json::from_slice(&out.stdout).ok()?;
    let dns = val
        .get("Self")
        .and_then(|s| s.get("DNSName"))
        .and_then(|d| d.as_str())?
        .trim()
        .trim_end_matches('.');
    if dns.is_empty() {
        None
    } else {
        Some(dns.to_string())
    }
}

fn resolve_bind_addr(
    opts: &ServeOptions,
) -> Result<(SocketAddr, Option<Ipv4Addr>, Option<String>), String> {
    let port = opts.port.unwrap_or(DEFAULT_PORT);
    if opts.tailscale {
        if opts.bind.is_some() {
            return Err(
                "cannot combine `--tailscale` with explicit `--bind` (use `--port` with `--tailscale`)"
                    .to_string(),
            );
        }
        let ts_ip = detect_tailscale_ipv4()?;
        let ts_dns = detect_tailscale_dns_name();
        return Ok((SocketAddr::new(IpAddr::V4(ts_ip), port), Some(ts_ip), ts_dns));
    }
    if let Some(ref raw) = opts.bind {
        let addr: SocketAddr = if let Ok(sa) = raw.parse::<SocketAddr>() {
            sa
        } else if let Ok(ip) = raw.parse::<IpAddr>() {
            SocketAddr::new(ip, port)
        } else {
            return Err(format!(
                "invalid `--bind` address `{raw}` (expected `IP:PORT`, `[IPv6]:PORT`, or bare `IP`)"
            ));
        };
        let (ts_ip, ts_dns) = if addr.ip().is_unspecified() {
            (detect_tailscale_ipv4().ok(), detect_tailscale_dns_name())
        } else {
            (None, None)
        };
        return Ok((addr, ts_ip, ts_dns));
    }
    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
    Ok((addr, None, None))
}

/// Starts the standalone `lamx serve` HTTP + SSE server in background threads.
pub fn start_server(opts: ServeOptions) -> Result<ServeHandle, String> {
    start_server_internal(opts, false)
}

fn start_server_internal(mut opts: ServeOptions, live_mode: bool) -> Result<ServeHandle, String> {
    opts.poll_ms = opts.poll_ms.clamp(100, 10_000);
    opts.quality = opts.quality.clamp(20, 98);
    if let Some(ref mut b) = opts.brick {
        let resolved = resolve_brick_json_path(b);
        if !resolved.is_file() {
            return Err(format!(
                "--brick file does not exist: {} (checked {})",
                b.display(),
                resolved.display()
            ));
        }
        *b = resolved;
    }
    if let Some(ref mut c) = opts.compare {
        let resolved = resolve_brick_json_path(c);
        if !resolved.is_file() {
            return Err(format!(
                "--compare file does not exist: {} (checked {})",
                c.display(),
                resolved.display()
            ));
        }
        *c = resolved;
    }
    if let Some(ref a) = opts.adjoint
        && !a.is_file()
    {
        return Err(format!("--adjoint file does not exist: {}", a.display()));
    }

    let (bind_addr, ts_ip, ts_dns) = resolve_bind_addr(&opts)?;
    let listener = TcpListener::bind(bind_addr)
        .map_err(|e| format!("failed to bind `lamx serve` on {bind_addr}: {e}"))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| format!("failed to inspect bound address: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("failed to configure listener: {e}"))?;

    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let backend_name = rt.backend().to_string();
    let device_name = rt.device_name().to_string();
    let initial = scan_workspace(&opts, &backend_name, &device_name, 1);

    let shared = Arc::new(SharedServer {
        opts: opts.clone(),
        backend_name,
        device_name,
        workspace: RwLock::new(initial),
        live: RwLock::new(LiveOverlay::default()),
        engine: Mutex::new(RenderEngine::new(rt)),
        gen_notify: (Mutex::new(1u64), Condvar::new()),
        active_conns: AtomicUsize::new(0),
        active_sse: AtomicUsize::new(0),
        shutdown: AtomicBool::new(false),
    });

    let watcher_thread = if !live_mode {
        let watcher_shared = Arc::clone(&shared);
        let poll_dur = Duration::from_millis(opts.poll_ms);
        Some(
            thread::Builder::new()
                .name("lamx-serve-watcher".to_string())
                .spawn(move || {
                    while !watcher_shared.shutdown.load(Ordering::Relaxed) {
                        thread::sleep(poll_dur);
                        if watcher_shared.shutdown.load(Ordering::Relaxed) {
                            break;
                        }
                        watcher_shared.refresh_disk();
                    }
                })
                .map_err(|e| format!("failed to spawn watcher thread: {e}"))?,
        )
    } else {
        None
    };

    let accept_shared = Arc::clone(&shared);
    let accept_thread = thread::Builder::new()
        .name("lamx-serve-accept".to_string())
        .spawn(move || {
            while !accept_shared.shutdown.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _peer)) => {
                        if accept_shared.shutdown.load(Ordering::Relaxed) {
                            break;
                        }
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));
                        if accept_shared.active_conns.load(Ordering::Relaxed) >= MAX_ACTIVE_CONNS {
                            send_json_error(
                                &mut stream,
                                "503 Service Unavailable",
                                "too many concurrent connections",
                                false,
                            );
                            continue;
                        }
                        let conn_shared = Arc::clone(&accept_shared);
                        let _ = thread::Builder::new()
                            .name("lamx-serve-conn".to_string())
                            .spawn(move || {
                                let Some(_guard) = AtomicCounterGuard::try_acquire(
                                    &conn_shared.active_conns,
                                    MAX_ACTIVE_CONNS,
                                ) else {
                                    send_json_error(
                                        &mut stream,
                                        "503 Service Unavailable",
                                        "too many concurrent connections",
                                        false,
                                    );
                                    return;
                                };
                                handle_connection(stream, &conn_shared);
                            });
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(15));
                    }
                    Err(_) => {
                        thread::sleep(Duration::from_millis(50));
                    }
                }
            }
        })
        .map_err(|e| format!("failed to spawn accept thread: {e}"))?;

    Ok(ServeHandle {
        addr: local_addr,
        tailscale_dns: ts_dns,
        tailscale_ip: ts_ip,
        shared,
        watcher_thread,
        accept_thread: Some(accept_thread),
    })
}

/// Runs standalone `lamx serve` in the foreground, printing connection URLs.
pub fn run_serve(opts: ServeOptions, json_mode: bool) -> Result<(), String> {
    let handle = start_server(opts.clone())?;
    let addr = handle.addr();
    let port = addr.port();

    if json_mode {
        let info = json!({
            "bind": addr.to_string(),
            "url": format!("http://{addr}"),
            "tailscale_ip": handle.tailscale_ip().map(|ip| ip.to_string()),
            "tailscale_url": handle.tailscale_dns().map(|dns| format!("http://{dns}:{port}"))
                .or_else(|| handle.tailscale_ip().map(|ip| format!("http://{ip}:{port}"))),
            "path": opts.path.display().to_string(),
            "backend": handle.backend_name(),
            "device_name": handle.device_name(),
            "poll_ms": opts.poll_ms,
        });
        println!("{}", serde_json::to_string(&info).unwrap_or_default());
        let _ = std::io::stdout().flush();
    } else {
        eprintln!("lamx serve — interactive HTML + SSE visual viewer");
        eprintln!("  Watching : {}", opts.path.display());
        eprintln!("  Backend  : {} ({})", handle.backend_name(), handle.device_name());
        if let Some(dns) = handle.tailscale_dns() {
            eprintln!("  Tailscale: http://{dns}:{port}");
        }
        if let Some(ip) = handle.tailscale_ip() {
            eprintln!("  TailnetIP: http://{ip}:{port}");
        }
        if addr.ip().is_loopback() {
            eprintln!("  Local    : http://{addr}");
            eprintln!("  SSH tip  : ssh -L {port}:localhost:{port} <remote-host>");
            eprintln!("  Tailscale: re-run with `--tailscale` to bind directly to your tailnet IP");
        } else if !opts.tailscale {
            eprintln!("  Listening: http://{addr}");
        }
        eprintln!("  Press Ctrl-C to stop.");
    }

    loop {
        thread::sleep(Duration::from_secs(3600));
    }
}

// ============================================================================
// Workspace Discovery & Lightweight Metadata Inspection
// ============================================================================

fn read_field_info(name: String, path: &Path) -> Option<FieldInfoDto> {
    let raw = fs::read_to_string(path).ok()?;
    let meta: VolumeFieldMeta = serde_json::from_str(&raw).ok()?;
    let xmin = meta.xs.first().copied().unwrap_or(0.0);
    let xmax = meta.xs.last().copied().unwrap_or(1.0);
    let ymin = meta.ys.first().copied().unwrap_or(0.0);
    let ymax = meta.ys.last().copied().unwrap_or(1.0);
    let zmin = meta.zs.first().copied().unwrap_or(0.0);
    let zmax = meta.zs.last().copied().unwrap_or(1.0);
    Some(FieldInfoDto {
        name,
        dims: meta.dims,
        domain_min: [xmin, ymin, zmin],
        domain_max: [xmax, ymax, zmax],
        scalars: meta.scalar_names,
    })
}

fn read_table_summary(name: String, path: &Path) -> Option<TableSummaryDto> {
    let t = TableArtifact::load_json(path).ok()?;
    Some(TableSummaryDto {
        name,
        title: t.title,
        columns: t.columns,
        units: t.units,
        row_count: t.rows.len(),
    })
}

fn register_brick(
    bricks: &mut BTreeMap<String, PathBuf>,
    order: &mut Vec<String>,
    path: PathBuf,
    fallback_label: &str,
) {
    let base_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .map(ToString::to_string)
        .unwrap_or_else(|| fallback_label.to_string());
    if bricks.values().any(|p| p == &path) {
        return;
    }
    let mut name = base_name.clone();
    let mut suffix = 2usize;
    while bricks.contains_key(&name) {
        name = format!("{base_name}#{suffix}");
        suffix += 1;
    }
    bricks.insert(name.clone(), path);
    order.push(name);
}

fn scan_workspace(
    opts: &ServeOptions,
    backend_name: &str,
    device_name: &str,
    generation: u64,
) -> DiscoveredWorkspace {
    let root = &opts.path;
    let title = opts.title.clone().unwrap_or_else(|| {
        root.file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty() && *s != ".")
            .map(ToString::to_string)
            .unwrap_or_else(|| {
                std::env::current_dir()
                    .ok()
                    .and_then(|p| p.file_name().and_then(|n| n.to_str()).map(ToString::to_string))
                    .unwrap_or_else(|| "lamx serve".to_string())
            })
    });

    let mut bricks: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut brick_order: Vec<String> = Vec::new();
    if let Some(ref b) = opts.brick {
        register_brick(&mut bricks, &mut brick_order, b.clone(), "primary.sdf.json");
    }
    let mut adjoint_path = opts.adjoint.clone();
    let mut frames: Vec<DiscoveredFrame> = Vec::new();
    let mut standalone_fields: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut standalone_waves: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut tables: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut images: BTreeMap<String, PathBuf> = BTreeMap::new();

    let resolved_single_brick = (!root.as_os_str().is_empty() && !root.is_dir() && !root.is_file())
        .then(|| resolve_brick_json_path(root))
        .filter(|p| p.is_file());

    if let Some(bp) = resolved_single_brick {
        register_brick(&mut bricks, &mut brick_order, bp, "hull.sdf.json");
    } else if root.is_file() {
        let fname = root
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("artifact")
            .to_string();
        if fname.ends_with(".sdf.json") || fname.ends_with(".sdf") {
            register_brick(
                &mut bricks,
                &mut brick_order,
                resolve_brick_json_path(root),
                "hull.sdf.json",
            );
        } else if fname.ends_with(".field.json") {
            standalone_fields.insert(fname, root.clone());
        } else if fname.ends_with(".wave.json") {
            standalone_waves.insert(fname, root.clone());
        } else if fname.ends_with(".table.json") {
            tables.insert(fname, root.clone());
        } else if fname.ends_with(".png") || fname.ends_with(".apng") {
            images.insert(fname, root.clone());
        } else if fname.ends_with(".adjoint.json") && adjoint_path.is_none() {
            adjoint_path = Some(root.clone());
        }
    } else if root.is_dir() {
        if let Ok(found) = discover_sequence_frames(root) {
            let is_seq = found.first().is_some_and(|f| {
                f.from_manifest
                    || found.len() > 1
                    || f.field_json
                        .as_ref()
                        .or(f.wave_json.as_ref())
                        .and_then(|p| p.file_name())
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("step_") || n.starts_with("frame_"))
            });
            if is_seq {
                frames = found;
            }
        }

        let seq_paths: std::collections::HashSet<PathBuf> = frames
            .iter()
            .flat_map(|f| {
                f.field_json
                    .clone()
                    .into_iter()
                    .chain(f.wave_json.clone().into_iter())
            })
            .collect();
        let has_manifest = frames.first().is_some_and(|f| f.from_manifest);
        let is_uncommitted_seq_file = |name: &str| {
            has_manifest && (name.starts_with("step_") || name.starts_with("frame_"))
        };

        let mut dir_bricks: Vec<PathBuf> = Vec::new();
        if let Ok(rd) = fs::read_dir(root) {
            for ent in rd.flatten() {
                let p = ent.path();
                // Skip symlinks inside watched directories so links cannot escape `root`.
                if !fs::symlink_metadata(&p).is_ok_and(|m| m.file_type().is_file()) {
                    continue;
                }
                let Some(name) = p.file_name().and_then(|n| n.to_str()).map(ToString::to_string)
                else {
                    continue;
                };
                if name.starts_with('.') {
                    continue;
                }
                if name.ends_with(".sdf.json") {
                    dir_bricks.push(p);
                } else if name.ends_with(".adjoint.json") && adjoint_path.is_none() {
                    adjoint_path = Some(p);
                } else if name.ends_with(".field.json")
                    && !seq_paths.contains(&p)
                    && !is_uncommitted_seq_file(&name)
                {
                    standalone_fields.insert(name, p);
                } else if name.ends_with(".wave.json")
                    && !seq_paths.contains(&p)
                    && !is_uncommitted_seq_file(&name)
                {
                    standalone_waves.insert(name, p);
                } else if name.ends_with(".table.json") {
                    tables.insert(name, p);
                } else if name.ends_with(".png") || name.ends_with(".apng") {
                    images.insert(name, p);
                }
            }
        }
        dir_bricks.sort();
        for b in dir_bricks {
            register_brick(&mut bricks, &mut brick_order, b, "hull.sdf.json");
        }
        if bricks.is_empty()
            && !frames.is_empty()
            && let Some(parent) = root.parent()
            && let Ok(rd) = fs::read_dir(parent)
        {
            let mut parent_bricks: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_file())
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.ends_with(".sdf.json"))
                })
                .collect();
            parent_bricks.sort();
            if parent_bricks.len() == 1 {
                register_brick(
                    &mut bricks,
                    &mut brick_order,
                    parent_bricks.pop().unwrap(),
                    "hull.sdf.json",
                );
            }
        }
    }

    if let Some(ref cmp) = opts.compare {
        register_brick(&mut bricks, &mut brick_order, cmp.clone(), "compare.sdf.json");
    }

    let mut fp = String::new();
    let push_stamp = |fp: &mut String, tag: &str, p: &Path| {
        if let Some(st) = file_stamp(p) {
            fp.push_str(&format!("{tag}:{}:{}:{};", p.display(), st.modified_ns, st.len));
        }
    };
    for name in &brick_order {
        if let Some(p) = bricks.get(name) {
            push_stamp(&mut fp, &format!("B({name})"), p);
        }
    }
    if let Some(ref a) = adjoint_path {
        push_stamp(&mut fp, "ADJ", a);
    }
    if root.is_dir() {
        let seq_manifest = root.join("sequence.json");
        push_stamp(&mut fp, "M", &seq_manifest);
    }
    fp.push_str(&format!("FN:{};", frames.len()));
    if let Some(last) = frames.last() {
        fp.push_str(&format!("FL:{}:{:.6};", last.step, last.t_s));
        if let Some(ref p) = last.field_json {
            push_stamp(&mut fp, "FF", p);
        }
        if let Some(ref p) = last.wave_json {
            push_stamp(&mut fp, "FW", p);
        }
    }
    for (k, p) in &standalone_fields {
        push_stamp(&mut fp, &format!("SF({k})"), p);
    }
    for (k, p) in &standalone_waves {
        push_stamp(&mut fp, &format!("SW({k})"), p);
    }
    for (k, p) in &tables {
        push_stamp(&mut fp, &format!("TB({k})"), p);
    }
    for (k, p) in &images {
        push_stamp(&mut fp, &format!("IM({k})"), p);
    }

    let mut max_amp = 0.0_f64;
    for f in &frames {
        if let Some(ref wp) = f.wave_json
            && let Some(a) = read_wave_meta_max_abs(wp)
        {
            max_amp = max_amp.max(a);
        }
    }
    let wave_max_amp_ref = (max_amp > 1.0e-7).then_some(max_amp);

    let frame_dtos: Vec<FrameSummaryDto> = frames
        .iter()
        .enumerate()
        .map(|(index, f)| {
            let pitch_rad = finite_or_zero(f.pitch_rad);
            FrameSummaryDto {
                index,
                step: f.step,
                t_s: finite_or_zero(f.t_s),
                z_ref: finite_or_zero(f.z_ref),
                cg: [
                    finite_or_zero(f.cg[0]),
                    finite_or_zero(f.cg[1]),
                    finite_or_zero(f.cg[2]),
                ],
                pitch_rad,
                pitch_deg: pitch_rad.to_degrees(),
                fx_n: finite_opt(f.fx_n),
                fz_n: finite_opt(f.fz_n),
                my_nm: finite_opt(f.my_nm),
                max_co: finite_opt(f.max_co),
                has_field: f.field_json.is_some(),
                has_wave: f.wave_json.is_some(),
            }
        })
        .collect();

    let latest_field_info = frames.iter().rev().find_map(|f| {
        f.field_json
            .as_ref()
            .and_then(|p| read_field_info(format!("step_{:05}", f.step), p))
    });

    let standalone_field_dtos: Vec<FieldInfoDto> = standalone_fields
        .iter()
        .filter_map(|(name, p)| read_field_info(name.clone(), p))
        .collect();

    let standalone_wave_names: Vec<String> = standalone_waves.keys().cloned().collect();

    let table_dtos: Vec<TableSummaryDto> = tables
        .iter()
        .filter_map(|(name, p)| read_table_summary(name.clone(), p))
        .collect();

    let image_dtos: Vec<ImageSummaryDto> = images
        .iter()
        .filter_map(|(name, p)| {
            let st = file_stamp(p)?;
            Some(ImageSummaryDto {
                name: name.clone(),
                size_bytes: st.len,
                version: (st.modified_ns % 1_000_000_000_000) as u64,
            })
        })
        .collect();

    let (pose_history, telemetry_history) = build_telemetry_and_pose(&frame_dtos);
    let adjoint_bricks = if adjoint_path.is_some() {
        brick_order.clone()
    } else {
        Vec::new()
    };

    let public = PublicStateDto {
        title,
        root: root.display().to_string(),
        backend: backend_name.to_string(),
        device_name: device_name.to_string(),
        generation,
        default_quality: opts.quality,
        run_status: RunStatusDto::default(),
        has_brick: !brick_order.is_empty(),
        brick_name: brick_order.first().cloned(),
        bricks: brick_order.clone(),
        has_adjoint: adjoint_path.is_some(),
        adjoint_bricks,
        wave_max_amp_ref,
        frames: frame_dtos,
        latest_field_info,
        standalone_fields: standalone_field_dtos,
        standalone_waves: standalone_wave_names,
        tables: table_dtos,
        images: image_dtos,
        pose_history,
        telemetry_history,
    };

    DiscoveredWorkspace {
        bricks,
        brick_order,
        adjoint_path,
        frames,
        wave_max_amp_ref,
        standalone_fields,
        standalone_waves,
        tables,
        images,
        fingerprint: fp,
        public,
    }
}

// ============================================================================
// HTTP/1.1 + SSE Request Handler
// ============================================================================

struct HttpRequest {
    method: String,
    path: String,
    query: BTreeMap<String, String>,
}

fn percent_decode(s: &str, plus_as_space: bool) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if plus_as_space && bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

enum ReadRequestError {
    TooLarge,
    Bad,
}

fn read_http_request(stream: &TcpStream) -> Result<HttpRequest, ReadRequestError> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let limited = stream.take((MAX_HEADER_BYTES + 1) as u64);
    let mut reader = BufReader::new(limited);
    let mut first_line = String::new();
    let n = reader
        .read_line(&mut first_line)
        .map_err(|_| ReadRequestError::Bad)?;
    if n == 0 {
        return Err(ReadRequestError::Bad);
    }
    let mut total = n;
    if total > MAX_HEADER_BYTES {
        return Err(ReadRequestError::TooLarge);
    }
    loop {
        let mut line = String::new();
        let m = reader
            .read_line(&mut line)
            .map_err(|_| ReadRequestError::Bad)?;
        total += m;
        if total > MAX_HEADER_BYTES {
            return Err(ReadRequestError::TooLarge);
        }
        if m == 0 || line == "\r\n" || line == "\n" {
            break;
        }
    }

    let mut parts = first_line.split_whitespace();
    let method = parts.next().ok_or(ReadRequestError::Bad)?.to_string();
    let target = parts.next().ok_or(ReadRequestError::Bad)?;
    let (raw_path, raw_query) = match target.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (target, None),
    };
    let mut query = BTreeMap::new();
    if let Some(qs) = raw_query {
        for pair in qs.split('&') {
            if pair.is_empty() {
                continue;
            }
            let (k, v) = match pair.split_once('=') {
                Some((k, v)) => (percent_decode(k, true), percent_decode(v, true)),
                None => (percent_decode(pair, true), String::new()),
            };
            query.insert(k, v);
        }
    }
    Ok(HttpRequest {
        method,
        path: percent_decode(raw_path, false),
        query,
    })
}

fn sanitize_header_value(v: &str) -> String {
    v.chars().filter(|&c| c != '\r' && c != '\n').collect()
}

fn send_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    extra_headers: &[(&str, String)],
    body: &[u8],
    head_only: bool,
) {
    let mut hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in extra_headers {
        let clean = sanitize_header_value(v);
        hdr.push_str(&format!("{k}: {clean}\r\n"));
    }
    hdr.push_str("\r\n");
    let _ = stream.write_all(hdr.as_bytes());
    if !head_only {
        let _ = stream.write_all(body);
    }
    let _ = stream.flush();
}

fn send_json_error_with_headers(
    stream: &mut TcpStream,
    status: &str,
    extra_headers: &[(&str, String)],
    msg: &str,
    head_only: bool,
) {
    let body = serde_json::to_vec(&json!({ "error": msg })).unwrap_or_default();
    send_response(
        stream,
        status,
        "application/json; charset=utf-8",
        extra_headers,
        &body,
        head_only,
    );
}

fn send_json_error(stream: &mut TcpStream, status: &str, msg: &str, head_only: bool) {
    send_json_error_with_headers(stream, status, &[], msg, head_only);
}

fn handle_connection(mut stream: TcpStream, shared: &SharedServer) {
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));
    let req = match read_http_request(&stream) {
        Ok(r) => r,
        Err(ReadRequestError::TooLarge) => {
            send_json_error(
                &mut stream,
                "431 Request Header Fields Too Large",
                "HTTP headers exceed limit",
                false,
            );
            return;
        }
        Err(ReadRequestError::Bad) => return,
    };
    let head_only = req.method == "HEAD";
    if req.method != "GET" && !head_only {
        send_json_error(
            &mut stream,
            "405 Method Not Allowed",
            "only GET and HEAD are supported",
            false,
        );
        return;
    }

    match req.path.as_str() {
        "/" | "/index.html" => {
            send_response(
                &mut stream,
                "200 OK",
                "text/html; charset=utf-8",
                &[],
                SERVE_UI_HTML.as_bytes(),
                head_only,
            );
        }
        "/api/state" => {
            let body = shared.public_state_json();
            send_response(
                &mut stream,
                "200 OK",
                "application/json; charset=utf-8",
                &[],
                body.as_bytes(),
                head_only,
            );
        }
        "/events" => {
            if head_only {
                send_response(
                    &mut stream,
                    "200 OK",
                    "text/event-stream; charset=utf-8",
                    &[],
                    &[],
                    true,
                );
            } else {
                handle_sse(&mut stream, shared);
            }
        }
        "/api/table" => {
            handle_table(&mut stream, shared, &req.query, head_only);
        }
        "/raw/image" => {
            handle_raw_image(&mut stream, shared, &req.query, head_only);
        }
        "/render/sdf" => {
            handle_render_sdf(&mut stream, shared, &req.query, head_only);
        }
        "/render/slice" => {
            handle_render_slice(&mut stream, shared, &req.query, head_only);
        }
        "/render/wave" => {
            handle_render_wave(&mut stream, shared, &req.query, head_only);
        }
        _ => {
            send_json_error(&mut stream, "404 Not Found", "unknown route", head_only);
        }
    }
}

fn handle_sse(stream: &mut TcpStream, shared: &SharedServer) {
    let Some(_sse_guard) = AtomicCounterGuard::try_acquire(&shared.active_sse, MAX_SSE_CONNS)
    else {
        send_json_error(
            stream,
            "503 Service Unavailable",
            "too many concurrent SSE streams",
            false,
        );
        return;
    };
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let hdr = concat!(
        "HTTP/1.1 200 OK\r\n",
        "Content-Type: text/event-stream; charset=utf-8\r\n",
        "Cache-Control: no-cache\r\n",
        "Connection: keep-alive\r\n",
        "X-Accel-Buffering: no\r\n\r\n"
    );
    if stream.write_all(hdr.as_bytes()).is_err() {
        return;
    }

    let (mut last_gen, init_data) = shared.public_state_with_gen();
    if stream
        .write_all(format!("event: state\ndata: {init_data}\n\n").as_bytes())
        .is_err()
        || stream.flush().is_err()
    {
        return;
    }

    let (lock, cvar) = &shared.gen_notify;
    while !shared.shutdown.load(Ordering::Relaxed) {
        let (cur_gen, timed_out) = {
            let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            if *guard != last_gen {
                (*guard, false)
            } else {
                let (guard, res) = cvar
                    .wait_timeout(guard, Duration::from_secs(15))
                    .unwrap_or_else(|e| e.into_inner());
                (*guard, res.timed_out())
            }
        };
        if shared.shutdown.load(Ordering::Relaxed) {
            break;
        }
        if cur_gen != last_gen {
            let (new_gen, data) = shared.public_state_with_gen();
            last_gen = new_gen.max(cur_gen);
            if stream
                .write_all(format!("event: state\ndata: {data}\n\n").as_bytes())
                .is_err()
                || stream.flush().is_err()
            {
                break;
            }
        } else if timed_out
            && (stream.write_all(b": keepalive\n\n").is_err() || stream.flush().is_err())
        {
            break;
        }
    }
}

fn handle_table(
    stream: &mut TcpStream,
    shared: &SharedServer,
    query: &BTreeMap<String, String>,
    head_only: bool,
) {
    let Some(name) = query.get("name") else {
        send_json_error(
            stream,
            "400 Bad Request",
            "missing `name` query param",
            head_only,
        );
        return;
    };
    {
        let live = shared.live.read().unwrap_or_else(|e| e.into_inner());
        if live.active {
            if let Some(tbl) = live.tables.get(name) {
                match serde_json::to_vec(tbl) {
                    Ok(bytes) => {
                        send_response(
                            stream,
                            "200 OK",
                            "application/json; charset=utf-8",
                            &[],
                            &bytes,
                            head_only,
                        );
                        return;
                    }
                    Err(e) => {
                        send_json_error(
                            stream,
                            "500 Internal Server Error",
                            &e.to_string(),
                            head_only,
                        );
                        return;
                    }
                }
            }
            send_json_error(
                stream,
                "404 Not Found",
                &format!("table `{name}` not found"),
                head_only,
            );
            return;
        }
    }
    let path = {
        let ws = shared.workspace.read().unwrap_or_else(|e| e.into_inner());
        ws.tables.get(name).cloned()
    };
    let Some(path) = path else {
        send_json_error(
            stream,
            "404 Not Found",
            &format!("table `{name}` not found"),
            head_only,
        );
        return;
    };
    match TableArtifact::load_json(&path)
        .and_then(|t| serde_json::to_vec(&t).map_err(|e| e.to_string()))
    {
        Ok(bytes) => send_response(
            stream,
            "200 OK",
            "application/json; charset=utf-8",
            &[],
            &bytes,
            head_only,
        ),
        Err(e) => send_json_error(stream, "500 Internal Server Error", &e, head_only),
    }
}

fn handle_raw_image(
    stream: &mut TcpStream,
    shared: &SharedServer,
    query: &BTreeMap<String, String>,
    head_only: bool,
) {
    let Some(name) = query.get("name") else {
        send_json_error(
            stream,
            "400 Bad Request",
            "missing `name` query param",
            head_only,
        );
        return;
    };
    let path = {
        let ws = shared.workspace.read().unwrap_or_else(|e| e.into_inner());
        ws.images.get(name).cloned()
    };
    let Some(path) = path else {
        send_json_error(
            stream,
            "404 Not Found",
            &format!("image `{name}` not found"),
            head_only,
        );
        return;
    };
    match fs::read(&path) {
        Ok(bytes) => send_response(stream, "200 OK", "image/png", &[], &bytes, head_only),
        Err(e) => send_json_error(
            stream,
            "500 Internal Server Error",
            &format!("failed reading image: {e}"),
            head_only,
        ),
    }
}

fn q_f64(q: &BTreeMap<String, String>, key: &str, default: f64) -> f64 {
    q.get(key)
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn q_u32(q: &BTreeMap<String, String>, key: &str, default: u32, lo: u32, hi: u32) -> u32 {
    q.get(key)
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(default)
        .clamp(lo, hi)
}

fn q_bool(q: &BTreeMap<String, String>, key: &str, default: bool) -> bool {
    match q.get(key).map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("1" | "true" | "yes" | "on") => true,
        Some("0" | "false" | "no" | "off") => false,
        _ => default,
    }
}

fn encode_image(
    width: u32,
    height: u32,
    rgb: &[u8],
    fmt: &str,
    quality: u8,
) -> Result<(&'static str, Vec<u8>), String> {
    if fmt.eq_ignore_ascii_case("png") {
        Ok(("image/png", encode_rgb_png(width, height, rgb)?))
    } else {
        Ok(("image/jpeg", encode_rgb_jpeg(width, height, rgb, quality)?))
    }
}

fn resolve_frame_idx(q: &BTreeMap<String, String>, frame_count: usize) -> Option<usize> {
    if frame_count == 0 {
        return None;
    }
    match q.get("frame").map(|s| s.as_str()) {
        None | Some("") | Some("latest") => Some(frame_count - 1),
        Some(raw) => raw.parse::<usize>().ok().map(|i| i.min(frame_count - 1)),
    }
}

fn handle_render_sdf(
    stream: &mut TcpStream,
    shared: &SharedServer,
    query: &BTreeMap<String, String>,
    head_only: bool,
) {
    let req_brick = query.get("brick").filter(|s| !s.is_empty()).cloned();
    let explicit_wave = query.get("wave").map(|s| s.as_str());

    enum BrickLookup {
        Found(
            String,
            BrickInput,
            AdjointInput,
            WaveInput,
            [f64; 3],
            f64,
            Option<f64>,
            bool,
        ),
        NotFound(String),
    }

    let lookup = {
        let live = shared.live.read().unwrap_or_else(|e| e.into_inner());
        if live.active {
            let bname = match req_brick {
                Some(ref n) => {
                    if live.bricks.contains_key(n) {
                        Ok(n.clone())
                    } else {
                        Err(format!("brick `{n}` not found"))
                    }
                }
                None => live
                    .brick_order
                    .first()
                    .cloned()
                    .ok_or_else(|| "no .sdf brick available in live session".to_string()),
            };
            match bname {
                Err(msg) => BrickLookup::NotFound(msg),
                Ok(name) => {
                    let stored = &live.bricks[&name];
                    let b_in = BrickInput::Memory {
                        version: stored.version,
                        brick: Arc::clone(&stored.brick),
                    };
                    let adj_in = match &stored.adjoint {
                        Some((v, bufs, rm)) => AdjointInput::Memory {
                            version: *v,
                            buffers: Arc::clone(bufs),
                            ref_mag: *rm,
                        },
                        None => AdjointInput::None,
                    };
                    let (w_in, cg, pitch_rad, lock_cam) = if explicit_wave == Some("none") {
                        let (cg, pitch, lock) = resolve_frame_idx(query, live.frames.len())
                            .map(|i| (live.frames[i].cg, live.frames[i].pitch_rad, true))
                            .unwrap_or(([0.0; 3], 0.0, false));
                        (WaveInput::None, cg, pitch, lock)
                    } else if let Some(wname) = explicit_wave.filter(|s| !s.is_empty()) {
                        let w = live
                            .standalone_waves
                            .get(wname)
                            .map(|(v, wf)| WaveInput::Memory {
                                version: *v,
                                wave: Arc::clone(wf),
                            })
                            .unwrap_or(WaveInput::None);
                        (w, [0.0; 3], 0.0, false)
                    } else if let Some(idx) = resolve_frame_idx(query, live.frames.len()) {
                        let f = &live.frames[idx];
                        let w = f
                            .wave
                            .as_ref()
                            .map(|(v, wf)| WaveInput::Memory {
                                version: *v,
                                wave: Arc::clone(wf),
                            })
                            .unwrap_or(WaveInput::None);
                        (w, f.cg, f.pitch_rad, true)
                    } else {
                        let w = live
                            .standalone_waves
                            .values()
                            .next()
                            .map(|(v, wf)| WaveInput::Memory {
                                version: *v,
                                wave: Arc::clone(wf),
                            })
                            .unwrap_or(WaveInput::None);
                        (w, [0.0; 3], 0.0, false)
                    };
                    BrickLookup::Found(
                        name,
                        b_in,
                        adj_in,
                        w_in,
                        cg,
                        pitch_rad,
                        live.wave_max_amp_ref,
                        lock_cam,
                    )
                }
            }
        } else {
            let ws = shared.workspace.read().unwrap_or_else(|e| e.into_inner());
            let bname = match req_brick {
                Some(ref n) => {
                    if ws.bricks.contains_key(n) {
                        Ok(n.clone())
                    } else {
                        Err(format!("brick `{n}` not found"))
                    }
                }
                None => ws.brick_order.first().cloned().ok_or_else(|| {
                    "no .sdf brick available in watched workspace (pass `--brick <hull.sdf>`)"
                        .to_string()
                }),
            };
            match bname {
                Err(msg) => BrickLookup::NotFound(msg),
                Ok(name) => {
                    let bp = ws.bricks[&name].clone();
                    let adj_in = match &ws.adjoint_path {
                        Some(p) => AdjointInput::Disk(p.clone()),
                        None => AdjointInput::None,
                    };
                    let (w_in, cg, pitch_rad, lock_cam) = if explicit_wave == Some("none") {
                        let (cg, pitch, lock) = resolve_frame_idx(query, ws.frames.len())
                            .map(|i| (ws.frames[i].cg, ws.frames[i].pitch_rad, true))
                            .unwrap_or(([0.0; 3], 0.0, false));
                        (WaveInput::None, cg, pitch, lock)
                    } else if let Some(wname) = explicit_wave.filter(|s| !s.is_empty()) {
                        let w = ws
                            .standalone_waves
                            .get(wname)
                            .cloned()
                            .map(WaveInput::Disk)
                            .unwrap_or(WaveInput::None);
                        (w, [0.0; 3], 0.0, false)
                    } else if let Some(idx) = resolve_frame_idx(query, ws.frames.len()) {
                        let f = &ws.frames[idx];
                        let w = f
                            .wave_json
                            .clone()
                            .map(WaveInput::Disk)
                            .unwrap_or(WaveInput::None);
                        (w, f.cg, f.pitch_rad, true)
                    } else {
                        let w = ws
                            .standalone_waves
                            .values()
                            .next()
                            .cloned()
                            .map(WaveInput::Disk)
                            .unwrap_or(WaveInput::None);
                        (w, [0.0; 3], 0.0, false)
                    };
                    BrickLookup::Found(
                        name,
                        BrickInput::Disk(bp),
                        adj_in,
                        w_in,
                        cg,
                        pitch_rad,
                        ws.wave_max_amp_ref,
                        lock_cam,
                    )
                }
            }
        }
    };

    let (cache_name, brick_in, adj_in, wave_in, cg, pitch_rad, wave_ref, lock_cam) = match lookup {
        BrickLookup::Found(a, b, c, d, e, f, g, h) => (a, b, c, d, e, f, g, h),
        BrickLookup::NotFound(msg) => {
            send_json_error(stream, "404 Not Found", &msg, head_only);
            return;
        }
    };

    let width = q_u32(query, "w", 960, 128, 2048);
    let height = q_u32(query, "h", 540, 96, 1536);
    let mode = query
        .get("mode")
        .and_then(|s| SdfRenderMode::from_str(s).ok())
        .unwrap_or(SdfRenderMode::Shaded);
    let ssaa = q_u32(query, "ssaa", 1, 1, 2);
    let quality = q_u32(query, "q", shared.opts.quality as u32, 20, 98) as u8;
    let fmt = query.get("fmt").map(|s| s.as_str()).unwrap_or("jpg");
    let adj_gain = q_f64(query, "adj_scale", 1.0).clamp(0.05, 50.0);

    let half_p = 0.5 * pitch_rad;
    let quat = [half_p.cos(), 0.0, half_p.sin(), 0.0];

    let mut opts = SdfRenderOptions {
        width,
        height,
        mode,
        azimuth_deg: q_f64(query, "az", -130.0),
        elevation_deg: q_f64(query, "el", 22.0).clamp(-85.0, 85.0),
        distance_scale: q_f64(query, "dist", 1.55).clamp(0.4, 8.0),
        cg,
        quat,
        show_water: q_bool(query, "water", true),
        show_lines: q_bool(query, "lines", false),
        show_floor: q_bool(query, "floor", false),
        wave_amp_scale: q_f64(query, "wave_amp", 1.0).clamp(0.0, 10.0),
        wave_max_amp_ref: wave_ref,
        ssaa,
        lock_camera_to_rest_pose: lock_cam,
        ..SdfRenderOptions::default()
    };

    // Release render engine lock before CPU JPEG/PNG encoding.
    let rgb_res = {
        let mut eng = match shared.engine.lock() {
            Ok(g) => g,
            Err(_) => {
                send_json_error(
                    stream,
                    "500 Internal Server Error",
                    "render engine lock poisoned",
                    head_only,
                );
                return;
            }
        };
        eng.render_sdf_rgb(
            &cache_name,
            brick_in,
            adj_in,
            wave_in,
            &mut opts,
            adj_gain,
        )
    };
    let res = rgb_res.and_then(|rgb| encode_image(width, height, &rgb, fmt, quality));

    match res {
        Ok((ct, bytes)) => send_response(stream, "200 OK", ct, &[], &bytes, head_only),
        Err(e) => send_json_error(stream, "500 Internal Server Error", &e, head_only),
    }
}

fn handle_render_slice(
    stream: &mut TcpStream,
    shared: &SharedServer,
    query: &BTreeMap<String, String>,
    head_only: bool,
) {
    enum FieldLookup {
        Disk(PathBuf),
        Memory(Arc<VolumeFieldArtifact>),
        Evicted(usize),
        NotFound,
    }

    let explicit_frame = query
        .get("frame")
        .filter(|s| !s.is_empty() && *s != "latest")
        .is_some();

    let source = {
        let live = shared.live.read().unwrap_or_else(|e| e.into_inner());
        if live.active {
            if let Some(src) = query.get("source").filter(|s| !s.is_empty()) {
                match live.standalone_fields.get(src) {
                    Some((_, vf)) => FieldLookup::Memory(Arc::clone(vf)),
                    None => FieldLookup::NotFound,
                }
            } else if let Some(idx) = resolve_frame_idx(query, live.frames.len()) {
                if let Some(vf) = live.frames[idx].field.as_ref() {
                    FieldLookup::Memory(Arc::clone(vf))
                } else if explicit_frame && live.frames[idx].field_info.is_some() {
                    FieldLookup::Evicted(live.frames[idx].step)
                } else if let Some(vf) = live.frames.iter().rev().find_map(|f| f.field.as_ref()) {
                    FieldLookup::Memory(Arc::clone(vf))
                } else if let Some((_, vf)) = live.standalone_fields.values().next() {
                    FieldLookup::Memory(Arc::clone(vf))
                } else {
                    FieldLookup::NotFound
                }
            } else if let Some((_, vf)) = live.standalone_fields.values().next() {
                FieldLookup::Memory(Arc::clone(vf))
            } else {
                FieldLookup::NotFound
            }
        } else {
            let ws = shared.workspace.read().unwrap_or_else(|e| e.into_inner());
            if let Some(src) = query.get("source").filter(|s| !s.is_empty()) {
                match ws.standalone_fields.get(src).cloned() {
                    Some(p) => FieldLookup::Disk(p),
                    None => FieldLookup::NotFound,
                }
            } else if let Some(idx) = resolve_frame_idx(query, ws.frames.len()) {
                match ws.frames[idx]
                    .field_json
                    .clone()
                    .or_else(|| ws.standalone_fields.values().next().cloned())
                {
                    Some(p) => FieldLookup::Disk(p),
                    None => FieldLookup::NotFound,
                }
            } else {
                match ws.standalone_fields.values().next().cloned() {
                    Some(p) => FieldLookup::Disk(p),
                    None => FieldLookup::NotFound,
                }
            }
        }
    };

    let axis = query
        .get("axis")
        .and_then(|s| SliceAxis::from_str(s).ok())
        .unwrap_or(SliceAxis::Y);
    let coord = query
        .get("coord")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite());
    let cmap = query
        .get("cmap")
        .and_then(|s| ColorMap::from_str(s).ok())
        .unwrap_or(ColorMap::Auto);
    let width = q_u32(query, "w", 960, 128, 2048);
    let height = query
        .get("h")
        .and_then(|s| s.parse::<u32>().ok())
        .map(|h| h.clamp(96, 1536));
    let quality = q_u32(query, "q", shared.opts.quality as u32, 20, 98) as u8;
    let fmt = query.get("fmt").map(|s| s.as_str()).unwrap_or("jpg");
    let req_field = query.get("field").cloned();
    let show_free_surface = q_bool(query, "fs", true);
    let show_solid = q_bool(query, "solid", true);
    let colorbar = q_bool(query, "cbar", true);

    let render_vf = |vf: &VolumeFieldArtifact| {
        let field_name = match req_field.as_deref() {
            Some(f) if !f.is_empty() && vf.scalars.contains_key(f) => f.to_string(),
            _ => ["alpha", "u_mag", "vorticity_mag", "p_rgh", "phi"]
                .iter()
                .find(|&&k| vf.scalars.contains_key(k))
                .map(|s| (*s).to_string())
                .or_else(|| vf.scalars.keys().next().cloned())
                .ok_or_else(|| "volume field contains no scalars".to_string())?,
        };
        let opts = SliceRenderOptions {
            field: field_name,
            axis,
            coord,
            width,
            height,
            cmap,
            vmin: None,
            vmax: None,
            show_free_surface,
            show_solid,
            colorbar,
        };
        render_volume_slice_rgb(vf, &opts)
    };

    let slice_res = match source {
        FieldLookup::NotFound => {
            send_json_error(
                stream,
                "404 Not Found",
                "no .field.json volume available in watched workspace",
                head_only,
            );
            return;
        }
        FieldLookup::Evicted(step) => {
            send_json_error_with_headers(
                stream,
                "410 Gone",
                &[("X-Lamx-Evicted", "1".to_string())],
                &format!(
                    "volume slice for step {step} was evicted from in-memory window (latest {MAX_LIVE_VOLUME_FIELDS} frames retained)"
                ),
                head_only,
            );
            return;
        }
        FieldLookup::Memory(vf) => render_vf(&vf),
        FieldLookup::Disk(path) => {
            let mut eng = match shared.engine.lock() {
                Ok(g) => g,
                Err(_) => {
                    send_json_error(
                        stream,
                        "500 Internal Server Error",
                        "render engine lock poisoned",
                        head_only,
                    );
                    return;
                }
            };
            eng.load_field_cached(&path).and_then(render_vf)
        }
    };

    let res = slice_res.and_then(|(w, h, rgb, summary)| {
        let (ct, bytes) = encode_image(w, h, &rgb, fmt, quality)?;
        Ok((ct, bytes, summary))
    });

    match res {
        Ok((ct, bytes, summary)) => {
            let headers = vec![
                ("X-Lamx-Field", summary.field),
                ("X-Lamx-Min", format!("{:.6}", summary.min_val)),
                ("X-Lamx-Max", format!("{:.6}", summary.max_val)),
                ("X-Lamx-Coord", format!("{:.4}", summary.coord)),
                ("X-Lamx-Cmap", summary.cmap.to_string()),
            ];
            send_response(stream, "200 OK", ct, &headers, &bytes, head_only);
        }
        Err(e) => send_json_error(stream, "500 Internal Server Error", &e, head_only),
    }
}

fn handle_render_wave(
    stream: &mut TcpStream,
    shared: &SharedServer,
    query: &BTreeMap<String, String>,
    head_only: bool,
) {
    enum WaveSource {
        Disk(PathBuf),
        Memory(Arc<WaveFieldArtifact>),
    }

    let (source, wave_ref): (Option<WaveSource>, Option<f64>) = {
        let live = shared.live.read().unwrap_or_else(|e| e.into_inner());
        if live.active {
            if let Some(src) = query.get("source").filter(|s| !s.is_empty()) {
                (
                    live.standalone_waves
                        .get(src)
                        .map(|(_, wf)| WaveSource::Memory(Arc::clone(wf))),
                    None,
                )
            } else if let Some(idx) = resolve_frame_idx(query, live.frames.len()) {
                let s = live.frames[idx]
                    .wave
                    .as_ref()
                    .map(|(_, wf)| WaveSource::Memory(Arc::clone(wf)))
                    .or_else(|| {
                        live.standalone_waves
                            .values()
                            .next()
                            .map(|(_, wf)| WaveSource::Memory(Arc::clone(wf)))
                    });
                (s, live.wave_max_amp_ref)
            } else {
                (
                    live.standalone_waves
                        .values()
                        .next()
                        .map(|(_, wf)| WaveSource::Memory(Arc::clone(wf))),
                    None,
                )
            }
        } else {
            let ws = shared.workspace.read().unwrap_or_else(|e| e.into_inner());
            if let Some(src) = query.get("source").filter(|s| !s.is_empty()) {
                (
                    ws.standalone_waves.get(src).cloned().map(WaveSource::Disk),
                    None,
                )
            } else if let Some(idx) = resolve_frame_idx(query, ws.frames.len()) {
                (
                    ws.frames[idx]
                        .wave_json
                        .clone()
                        .or_else(|| ws.standalone_waves.values().next().cloned())
                        .map(WaveSource::Disk),
                    ws.wave_max_amp_ref,
                )
            } else {
                (
                    ws.standalone_waves.values().next().cloned().map(WaveSource::Disk),
                    None,
                )
            }
        }
    };

    let Some(source) = source else {
        send_json_error(
            stream,
            "404 Not Found",
            "no .wave.json field available in watched workspace",
            head_only,
        );
        return;
    };

    let cmap = query
        .get("cmap")
        .and_then(|s| ColorMap::from_str(s).ok())
        .unwrap_or(ColorMap::RdBu);
    let width = q_u32(query, "w", 960, 128, 2048);
    let quality = q_u32(query, "q", shared.opts.quality as u32, 20, 98) as u8;
    let fmt = query.get("fmt").map(|s| s.as_str()).unwrap_or("jpg");
    let opts = WaveRenderOptions {
        width,
        height: None,
        cmap,
        vmax: wave_ref.map(|v| v as f32),
        mirror_y: q_bool(query, "mirror", true),
        colorbar: q_bool(query, "cbar", true),
    };

    let wave_res = match source {
        WaveSource::Memory(wf) => render_wave_field_rgb(&wf, &opts),
        WaveSource::Disk(path) => {
            let mut eng = match shared.engine.lock() {
                Ok(g) => g,
                Err(_) => {
                    send_json_error(
                        stream,
                        "500 Internal Server Error",
                        "render engine lock poisoned",
                        head_only,
                    );
                    return;
                }
            };
            eng.load_wave_cached(&path)
                .and_then(|wf| render_wave_field_rgb(&wf, &opts))
        }
    };

    let res = wave_res.and_then(|(w, h, rgb, summary)| {
        let (ct, bytes) = encode_image(w, h, &rgb, fmt, quality)?;
        Ok((ct, bytes, summary))
    });

    match res {
        Ok((ct, bytes, summary)) => {
            let headers = vec![
                ("X-Lamx-Min", format!("{:.6}", summary.min_eta_m)),
                ("X-Lamx-Max", format!("{:.6}", summary.max_eta_m)),
                ("X-Lamx-Max-Abs", format!("{:.6}", summary.max_abs_eta_m)),
            ];
            send_response(stream, "200 OK", ct, &headers, &bytes, head_only);
        }
        Err(e) => send_json_error(stream, "500 Internal Server Error", &e, head_only),
    }
}
