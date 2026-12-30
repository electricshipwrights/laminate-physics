//! Zero-dependency HTTP/1.1 + Server-Sent Events (SSE) interactive remote viewer for `lamx`
//! (`lamx serve`).
//!
//! Designed for remote SSH port-forwarding and Tailscale (`--tailscale`) viewing of both static
//! artifacts and live unsteady CFD / optimization runs, reusing `lam-render`'s GPU/CPU 3D SDF
//! raymarcher (with cached device buffers) and 2D slice / wave renderers over compressed JPEG/PNG.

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
use serde::Serialize;
use serde_json::{Value, json};

use crate::sequence::{DiscoveredFrame, discover_sequence_frames, read_wave_meta_max_abs};

pub const SERVE_GUIDE_MD: &str = r#"# Remote HTML & Live-Run Viewer (`lamx serve`)

Starts a lightweight, zero-dependency HTTP + Server-Sent Events (SSE) visual server for remote
SSH or Tailscale inspection of both finished artifacts and live unsteady CFD / optimization runs.

## Commands

```bash
# Serve a live CFD snapshots directory or workflow output directory on loopback (SSH tunnel)
lamx serve /tmp/study/snaps --brick /tmp/study/wigley.sdf
# On your laptop: ssh -L 8765:localhost:8765 remote-host  ->  http://localhost:8765

# Bind directly to your Tailscale IPv4 address (Tailnet-only, prints MagicDNS URL)
lamx serve /tmp/study/snaps --brick /tmp/study/wigley.sdf --tailscale --port 8765

# Inspect a single artifact directly (.sdf, .field.json, .wave.json, .table.json, or .png)
lamx serve hull.sdf --tailscale
lamx serve tank.field.json --tailscale
lamx serve drag_polar.table.json --port 8080
```

## Capabilities
- **Interactive 3D SDF + dynamic wave orbit:** cached GPU/CPU `SdfRenderSession` with progressive
  half-resolution JPEG drag + full-resolution settle, camera presets, waterlines, and PNG export.
- **Interactive 2D CFD slices & wave maps:** switch scalar field (`alpha`, `u_mag`, `vorticity_mag`,
  `p_rgh`, …), orthogonal axis (`x`/`y`/`z`), live physical coordinate slider, and colormaps.
- **Live run streaming:** watches `sequence.json`, `step_*.{field,wave}.json`, `*.table.json`, and
  `*.png`, pushing updates over SSE (`/events`) with Follow-Latest, scrubber playback, and live
  2-DOF heave/pitch + table plots.
"#;

const SERVE_UI_HTML: &str = include_str!("serve_ui.html");
const DEFAULT_PORT: u16 = 8765;
const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_ACTIVE_CONNS: usize = 64;
const MAX_SSE_CONNS: usize = 16;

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
    pub poll_ms: u64,
    pub quality: u8,
    pub title: Option<String>,
    pub backend: Backend,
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

#[derive(Clone, Debug, Serialize)]
struct FrameSummaryDto {
    index: usize,
    step: usize,
    t_s: f64,
    z_ref: f64,
    cg: [f64; 3],
    pitch_rad: f64,
    pitch_deg: f64,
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
struct PublicStateDto {
    title: String,
    root: String,
    backend: String,
    device_name: String,
    generation: u64,
    default_quality: u8,
    has_brick: bool,
    brick_name: Option<String>,
    frames: Vec<FrameSummaryDto>,
    latest_field_info: Option<FieldInfoDto>,
    standalone_fields: Vec<FieldInfoDto>,
    standalone_waves: Vec<String>,
    tables: Vec<TableSummaryDto>,
    images: Vec<ImageSummaryDto>,
    pose_history: Option<PoseHistoryDto>,
}

struct DiscoveredWorkspace {
    brick_path: Option<PathBuf>,
    frames: Vec<DiscoveredFrame>,
    wave_max_amp_ref: Option<f64>,
    standalone_fields: BTreeMap<String, PathBuf>,
    standalone_waves: BTreeMap<String, PathBuf>,
    tables: BTreeMap<String, PathBuf>,
    images: BTreeMap<String, PathBuf>,
    fingerprint: String,
    public: PublicStateDto,
}

struct RenderEngine {
    rt: Runtime,
    sdf_renderer: Option<SdfRaymarchRenderer>,
    sdf_session: Option<(PathBuf, FileStamp, SdfRenderSession)>,
    session_wave: Option<(PathBuf, FileStamp)>,
    cached_field: Option<(PathBuf, FileStamp, VolumeFieldArtifact)>,
    cached_wave: Option<(PathBuf, FileStamp, WaveFieldArtifact)>,
}

fn resolve_brick_json_path(path: &Path) -> PathBuf {
    let base = SdfBrickArtifact::resolve_base_path(path);
    PathBuf::from(format!("{}.json", base.to_string_lossy()))
}

impl RenderEngine {
    fn new(rt: Runtime) -> Self {
        Self {
            rt,
            sdf_renderer: None,
            sdf_session: None,
            session_wave: None,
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

    fn render_sdf_rgb(
        &mut self,
        brick_path: &Path,
        wave_path: Option<&Path>,
        opts: &SdfRenderOptions,
    ) -> Result<Vec<u8>, String> {
        if self.sdf_renderer.is_none() {
            self.sdf_renderer = Some(SdfRaymarchRenderer::new(&self.rt)?);
        }
        let brick_stamp = file_stamp(brick_path)
            .ok_or_else(|| format!("SDF brick not accessible: {}", brick_path.display()))?;
        let needs_brick = match &self.sdf_session {
            Some((p, s, _)) => p != brick_path || s != &brick_stamp,
            None => true,
        };
        if needs_brick {
            let brick = SdfBrickArtifact::read_laminate(brick_path)?;
            let renderer = self.sdf_renderer.as_ref().unwrap();
            let session = renderer.create_session(&brick, None)?;
            self.sdf_session = Some((brick_path.to_path_buf(), brick_stamp, session));
            self.session_wave = None;
        }

        // Load wave outside session borrow if changed.
        match wave_path {
            Some(wp) => {
                let wstamp = file_stamp(wp)
                    .ok_or_else(|| format!("wave file not accessible: {}", wp.display()))?;
                let needs_wave = match &self.session_wave {
                    Some((p, s)) => p != wp || s != &wstamp,
                    None => true,
                };
                if needs_wave {
                    let wf = self.load_wave_cached(wp)?;
                    let renderer = self.sdf_renderer.as_ref().unwrap();
                    let session = &mut self.sdf_session.as_mut().unwrap().2;
                    session.set_wave(renderer, Some(&wf))?;
                    self.session_wave = Some((wp.to_path_buf(), wstamp));
                }
            }
            None => {
                if self.session_wave.is_some() {
                    let renderer = self.sdf_renderer.as_ref().unwrap();
                    let session = &mut self.sdf_session.as_mut().unwrap().2;
                    session.set_wave(renderer, None)?;
                    self.session_wave = None;
                }
            }
        }

        let renderer = self.sdf_renderer.as_ref().unwrap();
        let session = &self.sdf_session.as_ref().unwrap().2;
        session.render_rgb(renderer, opts)
    }
}

struct SharedServer {
    opts: ServeOptions,
    backend_name: String,
    device_name: String,
    workspace: RwLock<DiscoveredWorkspace>,
    engine: Mutex<RenderEngine>,
    gen_notify: (Mutex<u64>, Condvar),
    active_conns: AtomicUsize,
    active_sse: AtomicUsize,
    shutdown: AtomicBool,
}

impl SharedServer {
    fn refresh(&self) {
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
            let (lock, cvar) = &self.gen_notify;
            let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
            *g = prev_gen + 1;
            cvar.notify_all();
        }
    }

    fn public_state_with_gen(&self) -> (u64, String) {
        let ws = self.workspace.read().unwrap_or_else(|e| e.into_inner());
        let json = serde_json::to_string(&ws.public).unwrap_or_else(|_| "{}".to_string());
        (ws.public.generation, json)
    }

    fn public_state_json(&self) -> String {
        self.public_state_with_gen().1
    }
}

/// Running handle for an embedded `lamx serve` HTTP/SSE server (useful both for CLI and tests).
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

fn resolve_bind_addr(opts: &ServeOptions) -> Result<(SocketAddr, Option<Ipv4Addr>, Option<String>), String> {
    let port = opts.port.unwrap_or(DEFAULT_PORT);
    if opts.tailscale {
        if opts.bind.is_some() {
            return Err("cannot combine `--tailscale` with explicit `--bind` (use `--port` with `--tailscale`)".to_string());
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

/// Starts the `lamx serve` HTTP + SSE server in background threads and returns a [`ServeHandle`].
pub fn start_server(mut opts: ServeOptions) -> Result<ServeHandle, String> {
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
        engine: Mutex::new(RenderEngine::new(rt)),
        gen_notify: (Mutex::new(1u64), Condvar::new()),
        active_conns: AtomicUsize::new(0),
        active_sse: AtomicUsize::new(0),
        shutdown: AtomicBool::new(false),
    });

    // Background watcher thread
    let watcher_shared = Arc::clone(&shared);
    let poll_dur = Duration::from_millis(opts.poll_ms);
    let watcher_thread = thread::Builder::new()
        .name("lamx-serve-watcher".to_string())
        .spawn(move || {
            while !watcher_shared.shutdown.load(Ordering::Relaxed) {
                thread::sleep(poll_dur);
                if watcher_shared.shutdown.load(Ordering::Relaxed) {
                    break;
                }
                watcher_shared.refresh();
            }
        })
        .map_err(|e| format!("failed to spawn watcher thread: {e}"))?;

    // Accept loop thread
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
        watcher_thread: Some(watcher_thread),
        accept_thread: Some(accept_thread),
    })
}

/// Runs `lamx serve` in the foreground, printing connection URLs (including Tailscale / SSH hints).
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
            eprintln!("  Local    : http://127.0.0.1:{port}");
            eprintln!("  SSH tip  : ssh -L {port}:localhost:{port} <remote-host>");
            eprintln!("  Tailscale: re-run with `--tailscale` to bind directly to your tailnet IP");
        } else if !opts.tailscale {
            eprintln!("  Listening: http://{addr}");
        }
        eprintln!("  Press Ctrl-C to stop.");
    }

    // Block foreground thread until interrupted.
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

    let mut brick_path = opts.brick.clone();
    let mut frames: Vec<DiscoveredFrame> = Vec::new();
    let mut standalone_fields: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut standalone_waves: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut tables: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut images: BTreeMap<String, PathBuf> = BTreeMap::new();

    let resolved_single_brick = (!root.is_dir() && !root.is_file())
        .then(|| resolve_brick_json_path(root))
        .filter(|p| p.is_file());

    if let Some(bp) = resolved_single_brick {
        if brick_path.is_none() {
            brick_path = Some(bp);
        }
    } else if root.is_file() {
        let fname = root
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("artifact")
            .to_string();
        if fname.ends_with(".sdf.json") || fname.ends_with(".sdf") {
            if brick_path.is_none() {
                brick_path = Some(resolve_brick_json_path(root));
            }
        } else if fname.ends_with(".field.json") {
            standalone_fields.insert(fname, root.clone());
        } else if fname.ends_with(".wave.json") {
            standalone_waves.insert(fname, root.clone());
        } else if fname.ends_with(".table.json") {
            tables.insert(fname, root.clone());
        } else if fname.ends_with(".png") || fname.ends_with(".apng") {
            images.insert(fname, root.clone());
        }
    } else if root.is_dir() {
        // Discover sequence frames if sequence.json or step_* files exist.
        if let Ok(found) = discover_sequence_frames(root) {
            // Only treat as a sequence if it came from sequence.json OR has >= 2 frames OR step_ prefix.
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
        if brick_path.is_none() {
            brick_path = dir_bricks.into_iter().next();
        }
        // Convenience: if serving a snapshots subdir with no local .sdf, check parent for an unambiguous single .sdf.
        if brick_path.is_none()
            && !frames.is_empty()
            && let Some(parent) = root.parent()
            && let Ok(rd) = fs::read_dir(parent)
        {
            let mut parent_bricks: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.ends_with(".sdf.json"))
                })
                .collect();
            parent_bricks.sort();
            if parent_bricks.len() == 1 {
                brick_path = parent_bricks.pop();
            }
        }
    }

    // Build fingerprint for cheap change detection.
    let mut fp = String::new();
    let push_stamp = |fp: &mut String, tag: &str, p: &Path| {
        if let Some(st) = file_stamp(p) {
            fp.push_str(&format!("{tag}:{}:{}:{};", p.display(), st.modified_ns, st.len));
        }
    };
    if let Some(ref b) = brick_path {
        push_stamp(&mut fp, "B", b);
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

    // Compute wave_max_amp_ref across sequence frames (metadata-only, super fast).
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
        .map(|(index, f)| FrameSummaryDto {
            index,
            step: f.step,
            t_s: f.t_s,
            z_ref: f.z_ref,
            cg: f.cg,
            pitch_rad: f.pitch_rad,
            pitch_deg: f.pitch_rad.to_degrees(),
            has_field: f.field_json.is_some(),
            has_wave: f.wave_json.is_some(),
        })
        .collect();

    let latest_field_info = frames
        .iter()
        .rev()
        .find_map(|f| {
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

    let pose_history = if frames.len() >= 2 {
        Some(PoseHistoryDto {
            steps: frames.iter().map(|f| f.step).collect(),
            t_s: frames.iter().map(|f| f.t_s).collect(),
            heave_m: frames.iter().map(|f| f.cg[2]).collect(),
            pitch_deg: frames.iter().map(|f| f.pitch_rad.to_degrees()).collect(),
        })
    } else {
        None
    };

    let brick_name = brick_path
        .as_ref()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .map(ToString::to_string);

    let public = PublicStateDto {
        title,
        root: root.display().to_string(),
        backend: backend_name.to_string(),
        device_name: device_name.to_string(),
        generation,
        default_quality: opts.quality,
        has_brick: brick_path.is_some(),
        brick_name,
        frames: frame_dtos,
        latest_field_info,
        standalone_fields: standalone_field_dtos,
        standalone_waves: standalone_wave_names,
        tables: table_dtos,
        images: image_dtos,
        pose_history,
    };

    DiscoveredWorkspace {
        brick_path,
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
    // Cap total bytes read before buffering so a single line without `\n` cannot allocate unboundedly.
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
    // Drain headers up to empty line.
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

fn send_json_error(stream: &mut TcpStream, status: &str, msg: &str, head_only: bool) {
    let body = serde_json::to_vec(&json!({ "error": msg })).unwrap_or_default();
    send_response(
        stream,
        status,
        "application/json; charset=utf-8",
        &[],
        &body,
        head_only,
    );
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

    // Read initial generation and JSON consistently under one workspace read lock.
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
        send_json_error(stream, "400 Bad Request", "missing `name` query param", head_only);
        return;
    };
    let path = {
        let ws = shared.workspace.read().unwrap();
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
    match TableArtifact::load_json(&path).and_then(|t| serde_json::to_vec(&t).map_err(|e| e.to_string()))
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
        send_json_error(stream, "400 Bad Request", "missing `name` query param", head_only);
        return;
    };
    let path = {
        let ws = shared.workspace.read().unwrap();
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
    let (brick_path, wave_path, cg, pitch_rad, wave_ref, lock_cam) = {
        let ws = shared.workspace.read().unwrap();
        let Some(bp) = ws.brick_path.clone() else {
            send_json_error(
                stream,
                "404 Not Found",
                "no .sdf brick available in watched workspace (pass `--brick <hull.sdf>`)",
                head_only,
            );
            return;
        };

        let explicit_wave = query.get("wave").map(|s| s.as_str());
        if explicit_wave == Some("none") {
            let (cg, pitch_rad, lock_cam) = resolve_frame_idx(query, ws.frames.len())
                .map(|idx| (ws.frames[idx].cg, ws.frames[idx].pitch_rad, true))
                .unwrap_or(([0.0; 3], 0.0, false));
            (bp, None, cg, pitch_rad, ws.wave_max_amp_ref, lock_cam)
        } else if let Some(wname) = explicit_wave.filter(|s| !s.is_empty()) {
            let wp = ws.standalone_waves.get(wname).cloned();
            (bp, wp, [0.0; 3], 0.0, None, false)
        } else if let Some(idx) = resolve_frame_idx(query, ws.frames.len()) {
            let f = &ws.frames[idx];
            (
                bp,
                f.wave_json.clone(),
                f.cg,
                f.pitch_rad,
                ws.wave_max_amp_ref,
                true,
            )
        } else {
            let wp = ws.standalone_waves.values().next().cloned();
            (bp, wp, [0.0; 3], 0.0, None, false)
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

    let half_p = 0.5 * pitch_rad;
    let quat = [half_p.cos(), 0.0, half_p.sin(), 0.0];

    let opts = SdfRenderOptions {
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
        eng.render_sdf_rgb(&brick_path, wave_path.as_deref(), &opts)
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
    let field_path = {
        let ws = shared.workspace.read().unwrap();
        if let Some(src) = query.get("source").filter(|s| !s.is_empty()) {
            ws.standalone_fields.get(src).cloned()
        } else if let Some(idx) = resolve_frame_idx(query, ws.frames.len()) {
            ws.frames[idx]
                .field_json
                .clone()
                .or_else(|| ws.standalone_fields.values().next().cloned())
        } else {
            ws.standalone_fields.values().next().cloned()
        }
    };
    let Some(field_path) = field_path else {
        send_json_error(
            stream,
            "404 Not Found",
            "no .field.json volume available in watched workspace",
            head_only,
        );
        return;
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

    let slice_res = {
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
        eng.load_field_cached(&field_path).and_then(|vf| {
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
        })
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
    let (wave_path, wave_ref) = {
        let ws = shared.workspace.read().unwrap();
        if let Some(src) = query.get("source").filter(|s| !s.is_empty()) {
            (ws.standalone_waves.get(src).cloned(), None)
        } else if let Some(idx) = resolve_frame_idx(query, ws.frames.len()) {
            (
                ws.frames[idx]
                    .wave_json
                    .clone()
                    .or_else(|| ws.standalone_waves.values().next().cloned()),
                ws.wave_max_amp_ref,
            )
        } else {
            (ws.standalone_waves.values().next().cloned(), None)
        }
    };
    let Some(wave_path) = wave_path else {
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

    let wave_res = {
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
        eng.load_wave_cached(&wave_path)
            .and_then(|wf| render_wave_field_rgb(&wf, &opts))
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
