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

# Open a watertight STL mesh or format-v2 SDFBrick in an interactive Metal 3D window
lamx view mesh wigley.stl --id hull_mesh --title "Wigley Hull"
lamx view sdf wigley.sdf --id hull_sdf --title "Wigley SDF Brick"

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
