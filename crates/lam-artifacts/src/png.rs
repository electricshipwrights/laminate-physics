//! Zero-dependency, zero-`unsafe` pure-Rust RGB PNG encoder (RFC 2083 + RFC 1950 stored zlib).

use std::fs;
use std::path::Path;

fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for &b in data {
        s1 = (s1 + b as u32) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

fn push_chunk(out: &mut Vec<u8>, tag: [u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(&tag);
    out.extend_from_slice(payload);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn encode_rgb_zlib(width: u32, height: u32, rgb: &[u8]) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err(format!("PNG dimensions must be positive (got {width}x{height})"));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| "PNG dimensions overflow".to_string())?;
    if rgb.len() != expected {
        return Err(format!(
            "RGB buffer length {} does not match {}x{}x3 ({expected})",
            rgb.len(),
            width,
            height
        ));
    }

    let stride = (width as usize) * 3;
    let mut raw = Vec::with_capacity((height as usize) * (stride + 1));
    for y in 0..(height as usize) {
        raw.push(0u8); // Filter type 0 (None)
        let row_start = y * stride;
        raw.extend_from_slice(&rgb[row_start..row_start + stride]);
    }

    // Wrap raw scanlines in a valid zlib stream using uncompressed DEFLATE stored blocks.
    let n_blocks = raw.len().div_ceil(65535).max(1);
    let mut zlib = Vec::with_capacity(2 + raw.len() + n_blocks * 5 + 4);
    zlib.push(0x78); // CMF: DEFLATE, 32K window
    zlib.push(0x01); // FLG: no dict, check bits (0x7801 % 31 == 0)
    let mut pos = 0usize;
    while pos < raw.len() {
        let len = (raw.len() - pos).min(65535);
        let is_final = pos + len >= raw.len();
        zlib.push(if is_final { 0x01 } else { 0x00 });
        let l16 = len as u16;
        zlib.extend_from_slice(&l16.to_le_bytes());
        zlib.extend_from_slice(&(!l16).to_le_bytes());
        zlib.extend_from_slice(&raw[pos..pos + len]);
        pos += len;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
    Ok(zlib)
}

fn make_ihdr(width: u32, height: u32) -> [u8; 13] {
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // color type: Truecolor RGB
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace
    ihdr
}

/// Encodes an 8-bit sRGB image (`rgb.len() == width * height * 3`, top-to-bottom row-major)
/// into a standards-compliant PNG byte buffer.
pub fn encode_rgb_png(width: u32, height: u32, rgb: &[u8]) -> Result<Vec<u8>, String> {
    let zlib = encode_rgb_zlib(width, height, rgb)?;
    let mut png = Vec::with_capacity(64 + zlib.len());
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    push_chunk(&mut png, *b"IHDR", &make_ihdr(width, height));
    push_chunk(&mut png, *b"IDAT", &zlib);
    push_chunk(&mut png, *b"IEND", &[]);
    Ok(png)
}

pub fn write_rgb_png(path: &Path, width: u32, height: u32, rgb: &[u8]) -> Result<(), String> {
    let bytes = encode_rgb_png(width, height, rgb)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))
}

/// Encodes a sequence of equal-sized 8-bit sRGB frames into a standards-compliant Animated PNG
/// (APNG) looping cleanly at `fps` frames per second (plays natively in Safari, Chrome, Firefox,
/// and macOS QuickLook with zero external dependencies).
pub fn encode_rgb_apng(
    width: u32,
    height: u32,
    frames: &[&[u8]],
    fps: u32,
) -> Result<Vec<u8>, String> {
    if frames.is_empty() {
        return Err("APNG requires at least one frame".to_string());
    }
    if frames.len() == 1 {
        return encode_rgb_png(width, height, frames[0]);
    }
    let delay_den = u16::try_from(fps.clamp(1, 120)).unwrap_or(15);
    let delay_num: u16 = 1;

    let mut out = Vec::new();
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    push_chunk(&mut out, *b"IHDR", &make_ihdr(width, height));

    // acTL: num_frames, num_plays (0 = infinite loop)
    let mut actl = [0u8; 8];
    actl[0..4].copy_from_slice(&(frames.len() as u32).to_be_bytes());
    actl[4..8].copy_from_slice(&0u32.to_be_bytes());
    push_chunk(&mut out, *b"acTL", &actl);

    let mut seq: u32 = 0;
    for (idx, frame_rgb) in frames.iter().enumerate() {
        let zlib = encode_rgb_zlib(width, height, frame_rgb)?;

        // fcTL: 26 bytes
        let mut fctl = [0u8; 26];
        fctl[0..4].copy_from_slice(&seq.to_be_bytes());
        seq += 1;
        fctl[4..8].copy_from_slice(&width.to_be_bytes());
        fctl[8..12].copy_from_slice(&height.to_be_bytes());
        fctl[12..16].copy_from_slice(&0u32.to_be_bytes()); // x_offset
        fctl[16..20].copy_from_slice(&0u32.to_be_bytes()); // y_offset
        fctl[20..22].copy_from_slice(&delay_num.to_be_bytes());
        fctl[22..24].copy_from_slice(&delay_den.to_be_bytes());
        fctl[24] = 0; // APNG_DISPOSE_OP_NONE
        fctl[25] = 0; // APNG_BLEND_OP_SOURCE
        push_chunk(&mut out, *b"fcTL", &fctl);

        if idx == 0 {
            push_chunk(&mut out, *b"IDAT", &zlib);
        } else {
            let mut fdat = Vec::with_capacity(4 + zlib.len());
            fdat.extend_from_slice(&seq.to_be_bytes());
            seq += 1;
            fdat.extend_from_slice(&zlib);
            push_chunk(&mut out, *b"fdAT", &fdat);
        }
    }

    push_chunk(&mut out, *b"IEND", &[]);
    Ok(out)
}

pub fn write_rgb_apng(
    path: &Path,
    width: u32,
    height: u32,
    frames: &[&[u8]],
    fps: u32,
) -> Result<(), String> {
    let bytes = encode_rgb_apng(width, height, frames, fps)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_valid_png_signature_and_chunks() {
        let rgb = vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
        let png = encode_rgb_png(2, 2, &rgb).unwrap();
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");

        let f0 = vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
        let f1 = vec![0, 0, 255, 255, 255, 0, 255, 0, 0, 0, 255, 255];
        let f2 = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        let apng = encode_rgb_apng(2, 2, &[&f0, &f1, &f2], 15).unwrap();
        assert_eq!(&apng[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        // Walk every PNG/APNG chunk, verifying CRC-32 and sequential fcTL/fdAT sequence numbers.
        let mut pos = 8usize;
        let mut seqs = Vec::new();
        let mut tags = Vec::new();
        while pos < apng.len() {
            let len = u32::from_be_bytes(apng[pos..pos + 4].try_into().unwrap()) as usize;
            let tag = &apng[pos + 4..pos + 8];
            let data = &apng[pos + 8..pos + 8 + len];
            let crc_stored = u32::from_be_bytes(apng[pos + 8 + len..pos + 12 + len].try_into().unwrap());
            let crc_calc = crc32(&apng[pos + 4..pos + 8 + len]);
            assert_eq!(crc_stored, crc_calc, "CRC mismatch on chunk {:?}", std::str::from_utf8(tag));
            tags.push(std::str::from_utf8(tag).unwrap().to_string());
            if tag == b"fcTL" || tag == b"fdAT" {
                seqs.push(u32::from_be_bytes(data[0..4].try_into().unwrap()));
            }
            pos += 12 + len;
        }
        assert_eq!(pos, apng.len());
        assert_eq!(tags, vec!["IHDR", "acTL", "fcTL", "IDAT", "fcTL", "fdAT", "fcTL", "fdAT", "IEND"]);
        assert_eq!(seqs, vec![0, 1, 2, 3, 4]);
    }
}
