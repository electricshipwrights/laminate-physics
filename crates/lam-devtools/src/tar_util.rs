//! Deterministic POSIX ustar/PAX `.tar.gz` writer and strict validating reader using system `gzip`.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

#[derive(Clone, Debug)]
pub struct TarEntry {
    pub path: String,
    pub mode: u32,
    pub data: Vec<u8>,
}

fn write_octal(buf: &mut [u8], val: u64) -> Result<(), String> {
    let width = buf.len() - 1;
    let s = format!("{val:0width$o}");
    if s.len() > width {
        return Err(format!(
            "tar octal field overflow: value {val} ({s}) does not fit in {width} octal digits"
        ));
    }
    buf[..width].copy_from_slice(s.as_bytes());
    buf[width] = 0;
    Ok(())
}

fn build_ustar_header(
    name: &str,
    prefix: &str,
    mode: u32,
    size: u64,
    typeflag: u8,
) -> Result<[u8; 512], String> {
    if name.len() > 100 || prefix.len() > 155 {
        return Err(format!(
            "tar header name/prefix overflow: name='{}' ({}) prefix='{}' ({})",
            name,
            name.len(),
            prefix,
            prefix.len()
        ));
    }
    let mut hdr = [0u8; 512];
    hdr[0..name.len()].copy_from_slice(name.as_bytes());
    write_octal(&mut hdr[100..108], (mode & 0o7777) as u64)?;
    write_octal(&mut hdr[108..116], 0)?; // uid
    write_octal(&mut hdr[116..124], 0)?; // gid
    write_octal(&mut hdr[124..136], size)?;
    write_octal(&mut hdr[136..148], 0)?; // mtime = 0 (deterministic)
    hdr[148..156].fill(b' '); // checksum placeholder
    hdr[156] = typeflag;
    hdr[257..263].copy_from_slice(b"ustar\0");
    hdr[263..265].copy_from_slice(b"00");
    hdr[345..345 + prefix.len()].copy_from_slice(prefix.as_bytes());

    let csum: u32 = hdr.iter().map(|&b| b as u32).sum();
    let csum_str = format!("{csum:06o}\0 ");
    hdr[148..156].copy_from_slice(csum_str.as_bytes());
    Ok(hdr)
}

fn split_ustar_name(path: &str) -> Option<(&str, &str)> {
    if path.len() <= 100 {
        return Some((path, ""));
    }
    for (idx, _) in path.rmatch_indices('/') {
        let prefix = &path[..idx];
        let name = &path[idx + 1..];
        if !name.is_empty() && name.len() <= 100 && prefix.len() <= 155 {
            return Some((name, prefix));
        }
    }
    None
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn format_pax_record(key: &str, value: &str) -> String {
    let body = format!(" {key}={value}\n");
    let mut len = body.len() + 1;
    loop {
        let s = format!("{len}{body}");
        if s.len() == len {
            return s;
        }
        len = s.len();
    }
}

fn push_padded_bytes(out: &mut Vec<u8>, data: &[u8]) {
    out.extend_from_slice(data);
    let rem = data.len() % 512;
    if rem != 0 {
        out.resize(out.len() + (512 - rem), 0);
    }
}

/// Encodes entries into a deterministic POSIX ustar/PAX tar byte stream (mtime=0, uid/gid=0).
pub fn encode_tar(entries: &[TarEntry]) -> Result<Vec<u8>, String> {
    const MAX_USTAR_SIZE: u64 = 0o77_777_777_777;
    let mut out = Vec::new();
    for entry in entries {
        let size = entry.data.len() as u64;
        let need_pax_size = size > MAX_USTAR_SIZE;
        let split = split_ustar_name(&entry.path);
        if let Some((name, prefix)) = split
            && !need_pax_size
        {
            let hdr = build_ustar_header(name, prefix, entry.mode, size, b'0')?;
            out.extend_from_slice(&hdr);
        } else {
            let mut pax_payload = String::new();
            if split.is_none() {
                pax_payload.push_str(&format_pax_record("path", &entry.path));
            }
            if need_pax_size {
                pax_payload.push_str(&format_pax_record("size", &size.to_string()));
            }
            let pax_hdr = build_ustar_header(
                "PaxHeader",
                "",
                0o644,
                pax_payload.len() as u64,
                b'x',
            )?;
            out.extend_from_slice(&pax_hdr);
            push_padded_bytes(&mut out, pax_payload.as_bytes());
            let (hdr_name, hdr_prefix) = split.unwrap_or_else(|| (truncate_utf8_bytes(&entry.path, 100), ""));
            let hdr_size = if need_pax_size { 0 } else { size };
            let hdr = build_ustar_header(hdr_name, hdr_prefix, entry.mode, hdr_size, b'0')?;
            out.extend_from_slice(&hdr);
        }
        push_padded_bytes(&mut out, &entry.data);
    }
    // Two 512-byte zero blocks terminate the archive.
    out.resize(out.len() + 1024, 0);
    Ok(out)
}

/// Writes a deterministic `.tar.gz` archive (gzip `-n` strips filename and timestamp).
pub fn write_tar_gz(out_path: &Path, entries: &[TarEntry]) -> Result<(), String> {
    let tar_bytes = encode_tar(entries)?;
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let out_file =
        File::create(out_path).map_err(|e| format!("create {}: {e}", out_path.display()))?;
    let mut child = Command::new("gzip")
        .args(["-n", "-c"])
        .stdin(Stdio::piped())
        .stdout(Stdio::from(out_file))
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn gzip: {e}"))?;
    {
        let mut stdin = child.stdin.take().ok_or("failed to open gzip stdin")?;
        stdin
            .write_all(&tar_bytes)
            .map_err(|e| format!("write tar to gzip: {e}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("wait gzip: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "gzip failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(())
}

fn parse_octal_field(field: &[u8]) -> Result<u64, String> {
    let s = std::str::from_utf8(field)
        .map_err(|e| format!("invalid utf8 in tar octal field: {e}"))?
        .trim_matches(|c: char| c == '\0' || c == ' ');
    if s.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(s, 8).map_err(|e| format!("invalid octal `{s}`: {e}"))
}

fn parse_cstr(field: &[u8]) -> String {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    String::from_utf8_lossy(&field[..end]).into_owned()
}

/// Parses PAX extended header key/value records over raw bytes (panic-free on malformed input).
pub fn parse_pax_records(payload: &[u8]) -> Result<(Option<String>, Option<usize>), String> {
    let mut pax_path = None;
    let mut pax_size = None;
    let mut rest = payload;
    while !rest.is_empty() {
        let Some(sp) = rest.iter().position(|&b| b == b' ') else {
            return Err("malformed PAX header: missing length delimiter".to_string());
        };
        let len_str = std::str::from_utf8(&rest[..sp])
            .map_err(|_| "malformed PAX header: non-UTF-8 length".to_string())?;
        let len: usize = len_str
            .parse()
            .map_err(|_| format!("malformed PAX header: invalid length `{len_str}`"))?;
        if len <= sp + 1 || len > rest.len() {
            return Err(format!(
                "malformed PAX header: record length {len} out of bounds (sp={sp}, rem={})",
                rest.len()
            ));
        }
        let rec = &rest[sp + 1..len];
        let rec = rec.strip_suffix(b"\n").unwrap_or(rec);
        if let Some(val) = rec.strip_prefix(b"path=") {
            let s = std::str::from_utf8(val)
                .map_err(|_| "malformed PAX header: non-UTF-8 path".to_string())?;
            pax_path = Some(s.to_string());
        } else if let Some(val) = rec.strip_prefix(b"size=") {
            let s = std::str::from_utf8(val)
                .map_err(|_| "malformed PAX header: non-UTF-8 size".to_string())?;
            let sz: usize = s
                .parse()
                .map_err(|_| format!("malformed PAX header: invalid size `{s}`"))?;
            pax_size = Some(sz);
        }
        rest = &rest[len..];
    }
    Ok((pax_path, pax_size))
}

/// Decodes a tar byte stream, rejecting symlinks (`2`), hardlinks (`1`), and truncated headers.
pub fn decode_tar(tar_bytes: &[u8]) -> Result<Vec<TarEntry>, String> {
    let mut entries = Vec::new();
    let mut pos = 0usize;
    let mut next_pax_path: Option<String> = None;
    let mut next_pax_size: Option<usize> = None;
    let mut next_gnu_longname: Option<String> = None;

    while pos < tar_bytes.len() {
        if pos + 512 > tar_bytes.len() {
            return Err(format!(
                "truncated tar header at offset {pos}: only {} trailing bytes remain",
                tar_bytes.len() - pos
            ));
        }
        let hdr = &tar_bytes[pos..pos + 512];
        if hdr.iter().all(|&b| b == 0) {
            break;
        }
        let stored_csum = parse_octal_field(&hdr[148..156])?;
        let calc_csum: u64 = hdr[..148].iter().map(|&b| b as u64).sum::<u64>()
            + 8 * (b' ' as u64)
            + hdr[156..512].iter().map(|&b| b as u64).sum::<u64>();
        if stored_csum != calc_csum {
            return Err(format!(
                "tar header checksum mismatch at offset {pos}: stored={stored_csum}, calc={calc_csum}"
            ));
        }

        let name = parse_cstr(&hdr[0..100]);
        let is_ustar = &hdr[257..263] == b"ustar\0" || &hdr[257..263] == b"ustar ";
        let prefix = if is_ustar {
            parse_cstr(&hdr[345..500])
        } else {
            String::new()
        };
        let mode = parse_octal_field(&hdr[100..108])? as u32;
        let hdr_size = parse_octal_field(&hdr[124..136])? as usize;
        let typeflag = hdr[156];
        let size = if matches!(typeflag, b'x' | b'g' | b'L') {
            hdr_size
        } else {
            next_pax_size.take().unwrap_or(hdr_size)
        };

        let data_start = pos + 512;
        let data_end = data_start
            .checked_add(size)
            .ok_or("tar entry size overflow")?;
        if data_end > tar_bytes.len() {
            return Err(format!(
                "truncated tar entry `{name}`: need {data_end} bytes, have {}",
                tar_bytes.len()
            ));
        }
        let payload = &tar_bytes[data_start..data_end];
        let padded_size = size
            .checked_add(511)
            .ok_or("tar entry padding overflow")?
            / 512
            * 512;
        pos = data_start
            .checked_add(padded_size)
            .ok_or("tar offset overflow")?;

        match typeflag {
            b'x' => {
                let (p, sz) = parse_pax_records(payload)?;
                if p.is_some() {
                    next_pax_path = p;
                }
                if sz.is_some() {
                    next_pax_size = sz;
                }
            }
            b'g' => {
                // Global PAX header — ignore
            }
            b'L' => {
                next_gnu_longname = Some(parse_cstr(payload));
            }
            b'1' | b'2' => {
                let full_name = next_pax_path
                    .take()
                    .or_else(|| next_gnu_longname.take())
                    .unwrap_or_else(|| {
                        if prefix.is_empty() {
                            name
                        } else {
                            format!("{prefix}/{name}")
                        }
                    });
                return Err(format!("Unsupported link entry in archive: `{full_name}`"));
            }
            b'5' => {
                next_pax_path = None;
                next_pax_size = None;
                next_gnu_longname = None;
            }
            b'0' | 0 => {
                let full_name = next_pax_path
                    .take()
                    .or_else(|| next_gnu_longname.take())
                    .unwrap_or_else(|| {
                        if prefix.is_empty() {
                            name
                        } else {
                            format!("{prefix}/{name}")
                        }
                    });
                entries.push(TarEntry {
                    path: full_name,
                    mode,
                    data: payload.to_vec(),
                });
            }
            other => {
                return Err(format!("Unsupported tar entry typeflag {other} for `{name}`"));
            }
        }
    }
    Ok(entries)
}

/// Reads and decodes a `.tar.gz` archive using system `gzip -dc`.
pub fn read_tar_gz(tar_gz_path: &Path) -> Result<Vec<TarEntry>, String> {
    let mut child = Command::new("gzip")
        .args(["-dc"])
        .arg(tar_gz_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn gzip -dc: {e}"))?;
    let mut tar_bytes = Vec::new();
    {
        let mut stdout = child.stdout.take().ok_or("failed to open gzip stdout")?;
        stdout
            .read_to_end(&mut tar_bytes)
            .map_err(|e| format!("read decompressed tar: {e}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("wait gzip -dc: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "gzip -dc failed on {}: {}",
            tar_gz_path.display(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    decode_tar(&tar_bytes)
}
