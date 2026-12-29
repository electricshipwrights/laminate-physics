//! Lightweight Unix-domain-socket client for `Lam Studio` (`lam-stage`) on macOS/Unix.
//!
//! Speaks `lam-stage`'s newline-delimited JSON protocol (`{"tool": ..., "arguments": ...}\n`)
//! directly over `$LAM_STAGE_SOCKET` or `~/Library/Caches/lam-stage/stage.sock`, with zero MCP overhead.

use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::{Value, json};

pub const VIEW_GUIDE_MD: &str = r#"# Live 3D / 2D Visualization (`lamx view`)

Connects directly to a running `Lam Studio` (`lam-stage`) window server over its local Unix domain
socket (`~/Library/Caches/lam-stage/stage.sock` or `--code <XXX-XXX>`) without needing MCP.

## Commands

```bash
# Check if Lam Studio is running and list open windows
lamx view status

# Open a watertight STL mesh or format-v2 SDFBrick (with optional dynamic wave field) in an interactive Metal 3D window
lamx view mesh wigley.stl --id hull_mesh --title "Wigley Hull"
lamx view sdf wigley.sdf --wave wake.wave.json --mode shaded --show-lines --id hull_sdf --title "Wigley + Waves"

# Stream a directory of `.wave.json` (or `sequence.json`) CFD snapshots live into a Lam Studio 3D window
lamx view play wigley.sdf --waves-dir tank_snaps --fps 15 --loops 2 --show-lines --id hull_play

# For headless macOS/Linux PNG/APNG/MP4 rendering, CFD slices, .vtr & free-surface STL export, see `lamx guide render`.

# Plot a TableArtifact (e.g. GZ righting-arm curve) in a Retina 2D plot window
lamx view plot wigley_gz.table.json --x heel_deg --y gz_m --id gz_plot

# Render an offscreen PNG snapshot of any open window for visual inspection
lamx view snapshot --id hull_mesh -o /tmp/hull_check.png --ssaa 4
```
"#;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SessionInfo {
    socket_path: String,
}

pub struct SdfViewOptions {
    pub mode: i32,
    pub show_water: bool,
    pub show_lines: bool,
    pub azimuth_deg: f64,
    pub elevation_deg: f64,
    pub wave_amp_scale: f64,
    pub wave_max_amp_ref: Option<f64>,
    pub cg: [f64; 3],
    pub pitch_rad: f64,
}

impl Default for SdfViewOptions {
    fn default() -> Self {
        Self {
            mode: 0,
            show_water: true,
            show_lines: false,
            azimuth_deg: -126.0,
            elevation_deg: 23.0,
            wave_amp_scale: 1.0,
            wave_max_amp_ref: None,
            cg: [0.0; 3],
            pitch_rad: 0.0,
        }
    }
}

/// Live handle returned by [`StageClient::open_sdf_brick_view_handle`] enabling in-place
/// `waveEta` GPU buffer streaming and 2-DOF pose updates (`lamx view play`).
pub struct SdfViewHandle {
    pub response: Value,
    pub window_id: String,
    pub wave_eta_id: String,
    pub wave_len: usize,
    local_min: [f64; 3],
    local_max: [f64; 3],
    open_args: Value,
}

/// Transforms all 8 corners of a local brick AABB `[local_min, local_max]` by `cg + R_y(pitch_rad) * p`
/// so raymarch bounds stay tight around a pitching/heaving hull (matching `SdfRaymarchRenderer::render_rgb`).
fn transformed_world_aabb(
    local_min: [f64; 3],
    local_max: [f64; 3],
    cg: [f64; 3],
    pitch_rad: f64,
) -> ([f64; 3], [f64; 3]) {
    let (sp, cp) = pitch_rad.sin_cos();
    let mut wmin = [f64::INFINITY; 3];
    let mut wmax = [f64::NEG_INFINITY; 3];
    for &lx in &[local_min[0], local_max[0]] {
        for &ly in &[local_min[1], local_max[1]] {
            for &lz in &[local_min[2], local_max[2]] {
                // Rotation about +y by `pitch_rad` (matches quat (cos(p/2), 0, sin(p/2), 0))
                let wx = cg[0] + cp * lx + sp * lz;
                let wy = cg[1] + ly;
                let wz = cg[2] - sp * lx + cp * lz;
                wmin[0] = wmin[0].min(wx);
                wmin[1] = wmin[1].min(wy);
                wmin[2] = wmin[2].min(wz);
                wmax[0] = wmax[0].max(wx);
                wmax[1] = wmax[1].max(wy);
                wmax[2] = wmax[2].max(wz);
            }
        }
    }
    (wmin, wmax)
}

impl SdfViewOptions {
    fn azimuth_rad(&self) -> f64 {
        self.azimuth_deg.to_radians()
    }
    fn elevation_rad(&self) -> f64 {
        self.elevation_deg.to_radians()
    }
}

pub struct StageClient {
    pub socket_path: PathBuf,
}

impl StageClient {
    pub fn resolve(code: Option<&str>) -> Result<Self, String> {
        if let Some(raw_code) = code {
            let norm = normalize_code(raw_code);
            let sess_file = default_cache_dir()
                .join("sessions")
                .join(format!("{norm}.json"));
            let data = fs::read_to_string(&sess_file).map_err(|_| {
                format!(
                    "no active Lam Studio session found for pairing code `{norm}` ({})",
                    sess_file.display()
                )
            })?;
            let info: SessionInfo =
                serde_json::from_str(&data).map_err(|e| format!("invalid session JSON: {e}"))?;
            return Ok(Self {
                socket_path: PathBuf::from(info.socket_path),
            });
        }

        if let Ok(explicit) = env::var("LAM_STAGE_SOCKET")
            && !explicit.trim().is_empty()
        {
            return Ok(Self {
                socket_path: PathBuf::from(explicit),
            });
        }

        Ok(Self {
            socket_path: default_cache_dir().join("stage.sock"),
        })
    }

    #[cfg(unix)]
    pub fn is_reachable(&self) -> bool {
        std::os::unix::net::UnixStream::connect(&self.socket_path).is_ok()
    }

    #[cfg(not(unix))]
    pub fn is_reachable(&self) -> bool {
        false
    }

    #[cfg(unix)]
    pub fn call_raw(&self, tool: &str, arguments: Value) -> Result<Value, String> {
        use std::os::unix::net::UnixStream;
        use std::time::Duration;

        let mut stream = UnixStream::connect(&self.socket_path).map_err(|e| {
            format!(
                "Lam Studio is not reachable at {} ({e}). Launch `Lam Studio.app` or `lam-stage gui`.",
                self.socket_path.display()
            )
        })?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
        let req = json!({
            "tool": tool,
            "arguments": arguments,
        });
        let mut payload = serde_json::to_vec(&req).map_err(|e| e.to_string())?;
        payload.push(b'\n');
        stream
            .write_all(&payload)
            .map_err(|e| format!("failed writing to Lam Studio socket: {e}"))?;
        stream
            .flush()
            .map_err(|e| format!("failed flushing Lam Studio socket: {e}"))?;

        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        reader
            .read_line(&mut line)
            .map_err(|e| format!("failed reading response from Lam Studio: {e}"))?;
        if line.trim().is_empty() {
            return Err("Lam Studio closed connection without replying".to_string());
        }
        serde_json::from_str(&line)
            .map_err(|e| format!("malformed JSON from Lam Studio: {e} ({line})"))
    }

    #[cfg(not(unix))]
    pub fn call_raw(&self, _tool: &str, _arguments: Value) -> Result<Value, String> {
        Err("Lam Studio Unix socket bridge requires a Unix host".to_string())
    }

    /// Calls a Stage tool and unwraps its text/JSON/PNG payload.
    pub fn call_tool(&self, tool: &str, arguments: Value) -> Result<(Value, Option<Vec<u8>>), String> {
        let resp = self.call_raw(tool, arguments)?;
        let is_err = resp
            .get("isError")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let mut text_val: Option<Value> = None;
        let mut png_bytes: Option<Vec<u8>> = None;

        if let Some(items) = resp.get("content").and_then(Value::as_array) {
            for item in items {
                match item.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(s) = item.get("text").and_then(Value::as_str) {
                            if is_err {
                                return Err(format!("Lam Studio `{tool}` error: {s}"));
                            }
                            text_val = Some(
                                serde_json::from_str(s)
                                    .unwrap_or_else(|_| Value::String(s.to_string())),
                            );
                        }
                    }
                    Some("image") => {
                        if let Some(b64) = item.get("data").and_then(Value::as_str) {
                            png_bytes = Some(decode_base64(b64)?);
                        }
                    }
                    _ => {}
                }
            }
        }
        if is_err {
            return Err(format!("Lam Studio `{tool}` returned error: {resp}"));
        }
        Ok((text_val.unwrap_or(resp), png_bytes))
    }

    /// Loads a saved format-v2 `SDFBrick` via `load_sdf_brick` and binds it to an interactive
    /// `sdf_raymarch::render_two_level_sdf` 3D window via `open_view_kernel` with explicit `render`
    /// and `camera_paths` overrides (per `lam_sdf_brick/sdf_raymarch.guide.md`).
    pub fn open_sdf_brick_view(
        &self,
        abs_json: &Path,
        meta: &lam_artifacts::SdfBrickMeta,
        wave: Option<&lam_artifacts::WaveFieldArtifact>,
        opts: &SdfViewOptions,
        id: Option<&str>,
        title: Option<&str>,
        focus: bool,
    ) -> Result<Value, String> {
        let handle = self.open_sdf_brick_view_handle(abs_json, meta, wave, opts, id, title, focus)?;
        Ok(handle.response)
    }

    /// Same as [`Self::open_sdf_brick_view`], returning an [`SdfViewHandle`] so subsequent frames
    /// can update `waveEta` and `pose` in place without recreating the window.
    #[allow(clippy::too_many_arguments)]
    pub fn open_sdf_brick_view_handle(
        &self,
        abs_json: &Path,
        meta: &lam_artifacts::SdfBrickMeta,
        wave: Option<&lam_artifacts::WaveFieldArtifact>,
        opts: &SdfViewOptions,
        id: Option<&str>,
        title: Option<&str>,
        focus: bool,
    ) -> Result<SdfViewHandle, String> {
        let (loaded, _) = self.call_tool(
            "load_sdf_brick",
            json!({ "path": abs_json }),
        )?;
        let pool_id = loaded
            .get("pool")
            .or_else(|| loaded.get("buffers").and_then(|b| b.get("pool")))
            .and_then(Value::as_str)
            .ok_or_else(|| format!("load_sdf_brick response missing `pool` buffer id: {loaded}"))?
            .to_string();
        let slots_id = loaded
            .get("slots")
            .or_else(|| loaded.get("buffers").and_then(|b| b.get("slots")))
            .and_then(Value::as_str)
            .ok_or_else(|| format!("load_sdf_brick response missing `slots` buffer id: {loaded}"))?
            .to_string();
        let coarse_id = loaded
            .get("coarse")
            .or_else(|| loaded.get("buffers").and_then(|b| b.get("coarse")))
            .and_then(Value::as_str)
            .ok_or_else(|| format!("load_sdf_brick response missing `coarse` buffer id: {loaded}"))?
            .to_string();

        let lookup_buf = |key: &str| -> Option<String> {
            loaded
                .get(key)
                .or_else(|| loaded.get("buffers").and_then(|b| b.get(key)))
                .and_then(Value::as_str)
                .map(ToString::to_string)
        };
        let alloc_placeholder = || -> Result<String, String> {
            let (resp, _) = self.call_tool("alloc_buffer", json!({ "dtype": "f32", "length": 1 }))?;
            resp.get("id")
                .or_else(|| resp.get("buffer"))
                .and_then(Value::as_str)
                .map(ToString::to_string)
                .ok_or_else(|| format!("alloc_buffer response missing `id`: {resp}"))
        };
        let d_pool_id = match lookup_buf("dPool") {
            Some(id) => id,
            None => alloc_placeholder()?,
        };
        let d_coarse_id = match lookup_buf("dCoarse") {
            Some(id) => id,
            None => alloc_placeholder()?,
        };
        let (wave_eta_id, wave_len, wcfg_param) = if let Some(wf) = wave {
            wf.validate()?;
            let (resp, _) = self.call_tool(
                "alloc_buffer",
                json!({ "dtype": "f32", "length": wf.eta.len() }),
            )?;
            let wid = resp
                .get("id")
                .or_else(|| resp.get("buffer"))
                .and_then(Value::as_str)
                .map(ToString::to_string)
                .ok_or_else(|| format!("alloc_buffer response missing `id`: {resp}"))?;
            self.call_tool("write_buffer", json!({ "id": wid, "values": wf.eta }))?;
            let max_amp = opts
                .wave_max_amp_ref
                .unwrap_or_else(|| wf.max_abs_eta() as f64)
                .max(1.0e-5);
            (
                wid,
                wf.eta.len(),
                json!({
                    "nx": wf.nx,
                    "ny": wf.ny,
                    "originX": wf.origin[0],
                    "originY": wf.origin[1],
                    "dx": wf.spacing[0],
                    "dy": wf.spacing[1],
                    "maxAmp": max_amp,
                    "ampScale": opts.wave_amp_scale,
                    "symY": wf.sym_y,
                    "active": true,
                }),
            )
        } else {
            let wid = match lookup_buf("waveEta") {
                Some(id) => id,
                None => alloc_placeholder()?,
            };
            (
                wid,
                1usize,
                json!({
                    "nx": 1, "ny": 1, "originX": 0.0, "originY": 0.0, "dx": 1.0, "dy": 1.0,
                    "maxAmp": 0.0, "ampScale": 1.0, "symY": false, "active": false,
                }),
            )
        };

        let mut bmin = meta.origin;
        let mut bmax = [
            meta.origin[0] + (meta.dims[0].saturating_sub(1) as f64) * meta.spacing[0],
            meta.origin[1] + (meta.dims[1].saturating_sub(1) as f64) * meta.spacing[1],
            meta.origin[2] + (meta.dims[2].saturating_sub(1) as f64) * meta.spacing[2],
        ];
        if (0..=2).contains(&meta.sym_axis) {
            let ax = meta.sym_axis as usize;
            let half = (bmax[ax] - meta.sym_value).abs();
            bmin[ax] = meta.sym_value - half;
            bmax[ax] = meta.sym_value + half;
        }
        let local_min = bmin;
        let local_max = bmax;
        let (wmin, wmax) = transformed_world_aabb(local_min, local_max, opts.cg, opts.pitch_rad);
        let center = [
            0.5 * (local_min[0] + local_max[0]),
            0.5 * (local_min[1] + local_max[1]),
            0.5 * (local_min[2] + local_max[2]),
        ];
        let scale = (local_max[0] - local_min[0])
            .max(local_max[1] - local_min[1])
            .max(local_max[2] - local_min[2])
            .max(1e-3);
        let h_ref = meta.spacing[0].min(meta.spacing[1]).min(meta.spacing[2]);
        let fine_band = if meta.band > 0.0 {
            meta.band
        } else {
            3.5 * h_ref
        };
        let dims_param = json!({
            "nx": meta.dims[0],
            "ny": meta.dims[1],
            "nz": meta.dims[2],
            "blockSize": meta.block_size,
            "bdx": meta.block_dims[0],
            "bdy": meta.block_dims[1],
            "bdz": meta.block_dims[2],
            "cnx": meta.coarse.dims[0],
            "cny": meta.coarse.dims[1],
            "cnz": meta.coarse.dims[2],
            "symAxis": meta.sym_axis,
        });
        let geom_param = json!({
            "fineOrigin": { "x": meta.origin[0], "y": meta.origin[1], "z": meta.origin[2] },
            "fineSpacing": { "x": meta.spacing[0], "y": meta.spacing[1], "z": meta.spacing[2] },
            "coarseOrigin": { "x": meta.coarse.origin[0], "y": meta.coarse.origin[1], "z": meta.coarse.origin[2] },
            "coarseSpacing": { "x": meta.coarse.spacing[0], "y": meta.coarse.spacing[1], "z": meta.coarse.spacing[2] },
            "symValue": meta.sym_value,
        });
        let (sp, cp) = (0.5 * opts.pitch_rad).sin_cos();
        let mut args = json!({
            "bundle": "sdf_raymarch",
            "kernel": "render_two_level_sdf",
            "focus": focus,
            "buffers": {
                "pool": pool_id,
                "slots": slots_id,
                "coarse": coarse_id,
                "dPool": d_pool_id,
                "dCoarse": d_coarse_id,
                "waveEta": wave_eta_id,
            },
            "params": {
                "dims": dims_param,
                "geom": geom_param,
                "pose": {
                    "cg": { "x": opts.cg[0], "y": opts.cg[1], "z": opts.cg[2] },
                    "pivot": { "x": 0.0, "y": 0.0, "z": 0.0 },
                    "quat": { "wx": { "re": cp, "im": 0.0 }, "yz": { "re": sp, "im": 0.0 } },
                    "demihullOffset": 0.0,
                },
                "wcfg": wcfg_param,
                "rcfg": {
                    "width": 640, "height": 480, "mode": opts.mode,
                    "eye": {
                        "x": center[0] + 2.0 * scale * opts.elevation_rad().cos() * opts.azimuth_rad().cos(),
                        "y": center[1] + 2.0 * scale * opts.elevation_rad().cos() * opts.azimuth_rad().sin(),
                        "z": center[2] + 2.0 * scale * opts.elevation_rad().sin(),
                    },
                    "lookAt": { "x": center[0], "y": center[1], "z": center[2] },
                    "upHint": { "x": 0.0, "y": 0.0, "z": 1.0 },
                    "tanHalfFov": 0.42,
                    "boxMin": { "x": wmin[0], "y": wmin[1], "z": wmin[2] },
                    "boxMax": { "x": wmax[0], "y": wmax[1], "z": wmax[2] },
                    "dx": h_ref,
                    "epsSdf": 1.7 * h_ref,
                    "sliceNormal": { "x": 0.0, "y": 1.0, "z": 0.0 },
                    "sliceOffset": center[1],
                    "sceneScale": scale,
                    "fineBand": fine_band,
                    "jitterX": 0.5, "jitterY": 0.5,
                    "showWater": opts.show_water, "showLines": opts.show_lines, "lineSpacing": (0.2 * scale).max(0.05),
                    "showFloor": !opts.show_water, "floorZ": bmin[2],
                    "adjScale": 1.0, "outputLinear": true,
                },
            },
            "render": {
                "widthPath": "rcfg.width",
                "heightPath": "rcfg.height",
                "pixelDim": "N",
                "jitterXPath": "rcfg.jitterX",
                "jitterYPath": "rcfg.jitterY",
                "outputLinearPath": "rcfg.outputLinear",
            },
            "camera": {
                "target": center,
                "azimuth": opts.azimuth_rad(),
                "elevation": opts.elevation_rad(),
                "distance": 2.0 * scale,
                "tanHalfFov": 0.42,
            },
            "camera_paths": {
                "eyeX": "rcfg.eye.x",
                "eyeY": "rcfg.eye.y",
                "eyeZ": "rcfg.eye.z",
                "targetX": "rcfg.lookAt.x",
                "targetY": "rcfg.lookAt.y",
                "targetZ": "rcfg.lookAt.z",
                "tanHalfFov": "rcfg.tanHalfFov",
            },
        });
        if let Some(v) = id {
            args["id"] = json!(v);
        }
        if let Some(t) = title {
            args["title"] = json!(t);
        }
        let (res, _) = self.call_tool("open_view_kernel", args.clone())?;
        let window_id = id
            .map(ToString::to_string)
            .or_else(|| res.get("id").and_then(Value::as_str).map(ToString::to_string))
            .unwrap_or_else(|| "lamx_sdf".to_string());
        args["id"] = json!(&window_id);
        // Drop initial `camera` so subsequent in-place frame updates preserve user orbit state.
        if let Some(obj) = args.as_object_mut() {
            obj.remove("camera");
        }
        Ok(SdfViewHandle {
            response: res,
            window_id,
            wave_eta_id,
            wave_len,
            local_min,
            local_max,
            open_args: args,
        })
    }

    /// Updates an open [`SdfViewHandle`] in place with a new wave elevation heightfield and/or
    /// 2-DOF hull pose (`cg`, `pitch_rad`), updating world raymarch bounds (`boxMin`/`boxMax`)
    /// and reusing the GPU `waveEta` buffer whenever sizes match.
    pub fn update_sdf_view_frame(
        &self,
        handle: &mut SdfViewHandle,
        wave: Option<&lam_artifacts::WaveFieldArtifact>,
        cg: [f64; 3],
        pitch_rad: f64,
        wave_max_amp_ref: Option<f64>,
        wave_amp_scale: f64,
    ) -> Result<(), String> {
        if let Some(wf) = wave {
            wf.validate()?;
            if wf.eta.len() != handle.wave_len {
                let (resp, _) = self.call_tool(
                    "alloc_buffer",
                    json!({ "dtype": "f32", "length": wf.eta.len() }),
                )?;
                let wid = resp
                    .get("id")
                    .or_else(|| resp.get("buffer"))
                    .and_then(Value::as_str)
                    .map(ToString::to_string)
                    .ok_or_else(|| format!("alloc_buffer response missing `id`: {resp}"))?;
                handle.wave_eta_id = wid;
                handle.wave_len = wf.eta.len();
                handle.open_args["buffers"]["waveEta"] = json!(&handle.wave_eta_id);
            }
            self.call_tool(
                "write_buffer",
                json!({ "id": &handle.wave_eta_id, "values": wf.eta }),
            )?;
            let max_amp = wave_max_amp_ref
                .unwrap_or_else(|| wf.max_abs_eta() as f64)
                .max(1.0e-5);
            handle.open_args["params"]["wcfg"] = json!({
                "nx": wf.nx,
                "ny": wf.ny,
                "originX": wf.origin[0],
                "originY": wf.origin[1],
                "dx": wf.spacing[0],
                "dy": wf.spacing[1],
                "maxAmp": max_amp,
                "ampScale": wave_amp_scale,
                "symY": wf.sym_y,
                "active": true,
            });
        } else {
            handle.open_args["params"]["wcfg"]["active"] = json!(false);
        }
        let (sp, cp) = (0.5 * pitch_rad).sin_cos();
        handle.open_args["params"]["pose"] = json!({
            "cg": { "x": cg[0], "y": cg[1], "z": cg[2] },
            "pivot": { "x": 0.0, "y": 0.0, "z": 0.0 },
            "quat": { "wx": { "re": cp, "im": 0.0 }, "yz": { "re": sp, "im": 0.0 } },
            "demihullOffset": 0.0,
        });
        let (wmin, wmax) = transformed_world_aabb(handle.local_min, handle.local_max, cg, pitch_rad);
        handle.open_args["params"]["rcfg"]["boxMin"] =
            json!({ "x": wmin[0], "y": wmin[1], "z": wmin[2] });
        handle.open_args["params"]["rcfg"]["boxMax"] =
            json!({ "x": wmax[0], "y": wmax[1], "z": wmax[2] });
        handle.open_args["focus"] = json!(false);
        let _ = self.call_tool("open_view_kernel", handle.open_args.clone())?;
        Ok(())
    }
}

fn default_cache_dir() -> PathBuf {
    if let Ok(home) = env::var("HOME") {
        let mac_caches = Path::new(&home).join("Library/Caches");
        if mac_caches.is_dir() {
            return mac_caches.join("lam-stage");
        }
        return Path::new(&home).join(".cache/lam-stage");
    }
    PathBuf::from("/tmp/lam-stage")
}

fn normalize_code(raw: &str) -> String {
    let alnum: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_uppercase())
        .collect();
    if alnum.len() == 6 {
        format!("{}-{}", &alnum[..3], &alnum[3..])
    } else {
        alnum
    }
}

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        if b.is_ascii_whitespace() || b == b'=' {
            continue;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err(format!("invalid base64 byte 0x{b:02x}")),
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}
