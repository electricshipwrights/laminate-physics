//! Pure-Rust port of `scripts/fetch_remote_sources.py`: checksum-verified upstream validation
//! archive fetcher for `validation/remote_sources.json`.

use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use lam_scorecard::sha256::Sha256;
use serde_json::Value;

static FETCH_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

const USER_AGENT: &str =
    "laminate-physics-fetcher/1.0 (+https://github.com/electricshipwrights/laminate-physics)";

/// Minimal RFC 1321 MD5 implementation (zero external crate deps) for upstream archives that
/// only publish an MD5 checksum (e.g. legacy Zenodo / Mendeley records).
pub struct Md5 {
    state: [u32; 4],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Md5 {
    pub fn new() -> Self {
        Self {
            state: [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476],
            buf: [0; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        let pad_zeros = if self.buf_len <= 56 {
            56 - self.buf_len
        } else {
            64 - self.buf_len + 56
        };
        if pad_zeros > 0 {
            let zeros = [0u8; 64];
            self.update(&zeros[..pad_zeros]);
        }
        self.update(&bit_len.to_le_bytes());
        let mut out = String::with_capacity(32);
        for word in self.state {
            for b in word.to_le_bytes() {
                use std::fmt::Write;
                let _ = write!(out, "{b:02x}");
            }
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        const S: [u32; 64] = [
            7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
            5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
            4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
            6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
        ];
        const K: [u32; 64] = [
            0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee,
            0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
            0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be,
            0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
            0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa,
            0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
            0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
            0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
            0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c,
            0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
            0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05,
            0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
            0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039,
            0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
            0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1,
            0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
        ];
        let mut m = [0u32; 16];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            m[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        let [mut a, mut b, mut c, mut d] = self.state;
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let tmp = d;
            d = c;
            c = b;
            let sum = a.wrapping_add(f).wrapping_add(K[i]).wrapping_add(m[g]);
            b = b.wrapping_add(sum.rotate_left(S[i]));
            a = tmp;
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
    }
}

impl Default for Md5 {
    fn default() -> Self {
        Self::new()
    }
}

fn canonicalize_best_effort(path: &Path) -> PathBuf {
    if let Ok(c) = fs::canonicalize(path) {
        return c;
    }
    // Canonicalize the deepest existing ancestor, then append remaining components cleanly.
    let mut tail = Vec::new();
    let mut cur = path;
    loop {
        if let Ok(c) = fs::canonicalize(cur) {
            let mut out = c;
            for part in tail.into_iter().rev() {
                out.push(part);
            }
            return out;
        }
        match (cur.parent(), cur.file_name()) {
            (Some(parent), Some(name)) => {
                tail.push(name.to_os_string());
                cur = parent;
            }
            _ => return path.to_path_buf(),
        }
    }
}

fn validate_rel_parts(base_real: &Path, rel_parts: &[&str]) -> Result<PathBuf, String> {
    if rel_parts.is_empty() {
        return Err("Unsafe path component: empty relative path".to_string());
    }
    let mut joined = base_real.to_path_buf();
    for &part in rel_parts {
        if part.is_empty()
            || Path::new(part).is_absolute()
            || part.starts_with('~')
            || part.contains('\\')
        {
            return Err(format!(
                "Unsafe path component (must be relative): {part:?}"
            ));
        }
        let mut has_normal = false;
        for comp in Path::new(part).components() {
            match comp {
                Component::Normal(seg) => {
                    joined.push(seg);
                    has_normal = true;
                }
                Component::CurDir => {}
                Component::ParentDir => {
                    return Err(format!("Path traversal rejected: {part:?}"));
                }
                Component::RootDir | Component::Prefix(_) => {
                    return Err(format!(
                        "Unsafe path component (must be relative): {part:?}"
                    ));
                }
            }
        }
        if !has_normal {
            return Err(format!("Path traversal rejected: {part:?}"));
        }
    }
    Ok(joined)
}

/// Resolves `rel_parts` under `base_dir` while strictly preventing path traversal, absolute
/// escapes, or symlink escapes outside `base_dir` (including leaf directory symlinks).
pub fn safe_resolve_under(base_dir: &Path, rel_parts: &[&str]) -> Result<PathBuf, String> {
    let base_real = canonicalize_best_effort(base_dir);
    let joined = validate_rel_parts(&base_real, rel_parts)?;
    let candidate = canonicalize_best_effort(&joined);
    if !candidate.starts_with(&base_real) || candidate == base_real {
        return Err(format!(
            "Resolved path {:?} escapes root {:?}",
            candidate, base_real
        ));
    }
    Ok(candidate)
}

/// Read-only variant of `safe_resolve_under` for verifying repo archives inside Bazel runfiles,
/// where parent directories are real sandbox directories while leaf files are Bazel-managed
/// symlinks to workspace source files. Still rejects all `..`/absolute/`~` components and any
/// directory symlink escaping `base_dir`.
pub fn safe_resolve_under_readonly(base_dir: &Path, rel_parts: &[&str]) -> Result<PathBuf, String> {
    let base_real = canonicalize_best_effort(base_dir);
    let joined = validate_rel_parts(&base_real, rel_parts)?;
    let candidate_parent = joined
        .parent()
        .map(canonicalize_best_effort)
        .unwrap_or_else(|| base_real.clone());
    let leaf = joined
        .file_name()
        .ok_or_else(|| format!("Resolved path {:?} has no file name", joined))?;
    if !candidate_parent.starts_with(&base_real) {
        return Err(format!(
            "Resolved path {:?} escapes root {:?}",
            candidate_parent, base_real
        ));
    }
    let candidate = candidate_parent.join(leaf);
    if !candidate.starts_with(&base_real) || candidate == base_real {
        return Err(format!(
            "Resolved path {:?} escapes root {:?}",
            candidate, base_real
        ));
    }
    Ok(candidate)
}

/// Strictly validates that `url` uses `https://` with a valid host (no userinfo, backslashes,
/// whitespace/control characters, or malformed ports/IPv6 brackets).
pub fn validate_https_url(url: &str) -> Result<String, String> {
    let err = || {
        format!("Only https:// URLs with a valid host are allowed (got {url:?})")
    };
    if url.trim() != url || url.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(err());
    }
    if !url.as_bytes().get(..8).is_some_and(|p| p.eq_ignore_ascii_case(b"https://")) {
        return Err(err());
    }
    let rest = &url[8..];
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') || authority.contains('\\') {
        return Err(err());
    }
    let (host, port_opt) = if let Some(after_open) = authority.strip_prefix('[') {
        let Some((ipv6, tail)) = after_open.split_once(']') else {
            return Err(err());
        };
        if ipv6.is_empty() || !ipv6.chars().all(|c| c.is_ascii_hexdigit() || c == ':' || c == '.') {
            return Err(err());
        }
        let port = if tail.is_empty() {
            None
        } else if let Some(p) = tail.strip_prefix(':') {
            Some(p)
        } else {
            return Err(err());
        };
        (ipv6, port)
    } else if let Some((h, p)) = authority.split_once(':') {
        if p.contains(':') {
            return Err(err());
        }
        (h, Some(p))
    } else {
        (authority, None)
    };
    if let Some(p) = port_opt {
        let parsed: u16 = p.parse().map_err(|_| err())?;
        if parsed == 0 {
            return Err(err());
        }
    }
    if !authority.starts_with('[')
        && (host.is_empty()
            || host.starts_with('.')
            || host.ends_with('.')
            || host.starts_with('-')
            || host.ends_with('-')
            || host.contains("..")
            || !host
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-'))
    {
        return Err(err());
    }
    Ok(url.to_string())
}

fn format_commas(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

fn hash_file_sha256(path: &Path) -> Result<(u64, String), String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut total = 0u64;
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        total += n as u64;
    }
    Ok((total, h.finalize_hex()))
}

fn hash_file_md5(path: &Path) -> Result<(u64, String), String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut h = Md5::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut total = 0u64;
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        total += n as u64;
    }
    Ok((total, h.finalize_hex()))
}

/// Verifies a file against a `validation/remote_sources.json` entry (`size`, `sha256`, or `md5`).
pub fn verify_entry(path: &Path, entry: &Value) -> (bool, String) {
    if !path.is_file() {
        return (false, format!("missing: {}", path.display()));
    }
    let expected_size = entry.get("size").and_then(|v| v.as_u64());
    if let Some(exp_sha) = entry.get("sha256").and_then(|v| v.as_str()) {
        let (sz, digest) = match hash_file_sha256(path) {
            Ok(v) => v,
            Err(e) => return (false, e),
        };
        if let Some(es) = expected_size
            && sz != es
        {
            return (
                false,
                format!("size mismatch for {}: got {sz}, expected {es}", path.display()),
            );
        }
        if digest != exp_sha.to_ascii_lowercase() {
            return (
                false,
                format!(
                    "sha256 mismatch for {}: got {digest}, expected {exp_sha}",
                    path.display()
                ),
            );
        }
        return (
            true,
            format!("ok ({} B, sha256={}...)", format_commas(sz), &digest[..12]),
        );
    }
    if let Some(exp_md5) = entry.get("md5").and_then(|v| v.as_str()) {
        let (sz, digest) = match hash_file_md5(path) {
            Ok(v) => v,
            Err(e) => return (false, e),
        };
        if let Some(es) = expected_size
            && sz != es
        {
            return (
                false,
                format!("size mismatch for {}: got {sz}, expected {es}", path.display()),
            );
        }
        if digest != exp_md5.to_ascii_lowercase() {
            return (
                false,
                format!(
                    "md5 mismatch for {}: got {digest}, expected {exp_md5}",
                    path.display()
                ),
            );
        }
        return (
            true,
            format!("ok ({} B, md5={}...)", format_commas(sz), &digest[..12]),
        );
    }
    let sz = match fs::metadata(path) {
        Ok(m) => m.len(),
        Err(e) => return (false, format!("stat {}: {e}", path.display())),
    };
    if let Some(es) = expected_size
        && sz != es
    {
        return (
            false,
            format!("size mismatch for {}: got {sz}, expected {es}", path.display()),
        );
    }
    (
        true,
        format!("present ({} B, no checksum pinned)", format_commas(sz)),
    )
}

pub fn default_cache_dir() -> PathBuf {
    if let Ok(v) = env::var("LAMINATE_REMOTE_CACHE")
        && !v.trim().is_empty()
    {
        return crate::resolve_cli_path(v.trim());
    }
    let home = env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home).join(".cache/laminate-physics/remote")
}

fn create_exclusive_tmp(parent: &Path, attempt: u32) -> Result<PathBuf, String> {
    for _ in 0..16 {
        let seq = FETCH_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_path = parent.join(format!(
            ".fetch_{}_{}_{}_{}",
            std::process::id(),
            attempt,
            seq,
            stamp
        ));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&tmp_path) {
            Ok(_) => return Ok(tmp_path),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("create temp file {}: {e}", tmp_path.display())),
        }
    }
    Err("failed to allocate unique temp file".to_string())
}

pub fn download_verified(entry: &Value, dest_path: &Path, force: bool) -> Result<(), String> {
    if fs::symlink_metadata(dest_path).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(format!(
            "Refusing to write to symlink destination: {}",
            dest_path.display()
        ));
    }
    if dest_path.is_file() && !force {
        let (ok, msg) = verify_entry(dest_path, entry);
        if ok {
            println!("  [cached] {}: {msg}", dest_path.display());
            return Ok(());
        }
        return Err(format!(
            "Existing file failed verification ({msg}); pass --force to re-download"
        ));
    }

    let raw_url = entry
        .get("url")
        .and_then(|v| v.as_str())
        .ok_or("entry missing `url`")?;
    let url = validate_https_url(raw_url)?;
    let parent = dest_path
        .parent()
        .ok_or_else(|| format!("destination has no parent dir: {}", dest_path.display()))?;
    fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    let name = entry.get("name").and_then(|v| v.as_str()).unwrap_or("");
    println!("  [fetch]  {name} <- {url}");

    let mut last_err: Option<String> = None;
    for attempt in 1..=3 {
        let tmp_path = create_exclusive_tmp(parent, attempt)?;
        let status = Command::new("curl")
            .args([
                "-sSL",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--connect-timeout",
                "30",
                "--speed-time",
                "180",
                "--speed-limit",
                "1",
                "-w",
                "%{http_code}",
                "-A",
                USER_AGENT,
                "-o",
            ])
            .arg(&tmp_path)
            .arg("--")
            .arg(&url)
            .output();
        match status {
            Ok(out) => {
                let http_code: u16 = String::from_utf8_lossy(&out.stdout)
                    .trim()
                    .parse()
                    .unwrap_or(0);
                if out.status.success() && (200..300).contains(&http_code) {
                    let (ok, msg) = verify_entry(&tmp_path, entry);
                    if !ok {
                        let _ = fs::remove_file(&tmp_path);
                        return Err(format!("Verification failed after download: {msg}"));
                    }
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o644));
                    }
                    fs::rename(&tmp_path, dest_path).map_err(|e| {
                        let _ = fs::remove_file(&tmp_path);
                        format!("rename to {}: {e}", dest_path.display())
                    })?;
                    println!("  [saved]  {}: {msg}", dest_path.display());
                    return Ok(());
                }
                let _ = fs::remove_file(&tmp_path);
                let retryable = if http_code > 0 && !((200..300).contains(&http_code)) {
                    matches!(http_code, 429 | 500 | 502 | 503 | 504)
                } else {
                    true
                };
                let err_msg = String::from_utf8_lossy(&out.stderr).trim().to_string();
                let msg = if http_code > 0 && !((200..300).contains(&http_code)) {
                    format!("HTTP {http_code} for {url}")
                } else {
                    format!(
                        "curl exit {}: {err_msg}",
                        out.status.code().unwrap_or(-1)
                    )
                };
                last_err = Some(msg.clone());
                if retryable && attempt < 3 {
                    let wait_s = 3 * attempt;
                    println!("  [retry {attempt}/3] {msg}, sleeping {wait_s}s...");
                    thread::sleep(Duration::from_secs(wait_s as u64));
                    continue;
                }
                return Err(msg);
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp_path);
                return Err(format!("failed to invoke curl: {e}"));
            }
        }
    }
    Err(last_err.unwrap_or_else(|| "download failed".to_string()))
}

pub fn load_manifest(root: &Path) -> Result<Value, String> {
    let p = root.join("validation/remote_sources.json");
    let raw = fs::read_to_string(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", p.display()))
}

/// Verifies every `archive_in_repo` dataset file listed in `validation/remote_sources.json`.
pub fn verify_repo_archives(root: &Path) -> Result<Vec<(String, bool, String)>, String> {
    let manifest = load_manifest(root)?;
    let datasets = manifest
        .get("datasets")
        .and_then(|v| v.as_object())
        .ok_or("remote_sources.json missing `datasets` object")?;
    let mut results = Vec::new();
    for (ds_id, ds) in datasets {
        if !ds.get("archive_in_repo").and_then(|v| v.as_bool()).unwrap_or(false) {
            continue;
        }
        let repo_dir_rel = ds
            .get("repo_dir")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("dataset `{ds_id}` missing `repo_dir`"))?;
        if let Some(files) = ds.get("files").and_then(|v| v.as_array()) {
            for f in files {
                let fname = f
                    .get("name")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| format!("dataset `{ds_id}` file missing `name`"))?;
                let fpath = safe_resolve_under_readonly(root, &[repo_dir_rel, fname])?;
                let (ok, msg) = verify_entry(&fpath, f);
                results.push((format!("{ds_id}/{fname}"), ok, msg));
            }
        }
    }
    Ok(results)
}
