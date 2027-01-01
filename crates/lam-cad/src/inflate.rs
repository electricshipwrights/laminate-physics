//! zlib (RFC 1950) / DEFLATE (RFC 1951) decompression for compressed buffers inside 3DM files.

use std::ops::Range;

use crate::nurbs::CadError;

pub struct Inflate;

impl Inflate {
    /// Largest buffer that will be inflated. The declared size is read from the file before a
    /// single byte is decoded, so it has to be believable before memory is set aside for it.
    pub const MAX_OUTPUT: usize = 1 << 30;

    /// DEFLATE cannot expand its input by more than this factor (a run of 258-byte matches at
    /// two bits each).
    pub const MAX_RATIO: usize = 1032;

    /// Decompresses the zlib stream in `data[range]`: two header bytes, the DEFLATE data, and an
    /// Adler-32 checksum of the result. The output must be exactly `expected_size` bytes.
    pub fn zlib(data: &[u8], range: Range<usize>, expected_size: usize) -> Result<Vec<u8>, CadError> {
        zlib(data, range, expected_size)
    }

    pub fn adler32(bytes: &[u8]) -> u32 {
        adler32(bytes)
    }

    pub fn crc32(bytes: &[u8]) -> u32 {
        crc32(bytes)
    }

    /// Decompresses a raw DEFLATE (RFC 1951) stream with an optional exact expected size.
    pub fn deflate_raw(
        data: &[u8],
        expected_size: Option<usize>,
        max_output: usize,
    ) -> Result<Vec<u8>, CadError> {
        deflate_raw(data, expected_size, max_output)
    }

    /// Decompresses a single-member gzip (RFC 1952) stream and verifies its CRC-32 and ISIZE.
    pub fn gzip(data: &[u8]) -> Result<Vec<u8>, CadError> {
        gzip(data)
    }

    /// Extracts and CRC-verifies a single named entry from a ZIP archive (Stored or DEFLATE).
    pub fn zip_extract_member(archive: &[u8], member: &str) -> Result<Vec<u8>, CadError> {
        zip_extract_member(archive, member)
    }
}

const LENGTH_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

const LENGTH_EXTRA: [usize; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

const DIST_EXTRA: [usize; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Decompresses the zlib stream in `data[range]`: two header bytes, the DEFLATE data, and an
/// Adler-32 checksum of the result. The output must be exactly `expected_size` bytes.
pub fn zlib(data: &[u8], range: Range<usize>, expected_size: usize) -> Result<Vec<u8>, CadError> {
    if range.start > range.end || range.end > data.len() || range.end - range.start < 6 {
        return Err(CadError::Malformed(
            "compressed buffer is too short".to_string(),
        ));
    }
    let range_len = range.end - range.start;
    if expected_size > Inflate::MAX_OUTPUT || expected_size / Inflate::MAX_RATIO > range_len {
        return Err(CadError::Malformed(format!(
            "compressed buffer declares {expected_size} bytes, more than its {range_len} bytes can hold"
        )));
    }
    let cmf = usize::from(data[range.start]);
    let flg = usize::from(data[range.start + 1]);
    if (cmf & 0x0F) != 8
        || (cmf >> 4) > 7
        || (((cmf << 8) | flg) % 31) != 0
        || (flg & 0x20) != 0
    {
        return Err(CadError::Malformed(
            "compressed buffer is not a zlib stream".to_string(),
        ));
    }
    let trailer = range.end - 4;
    let mut decoder = Decoder::new(&data[range.start + 2..trailer], expected_size);
    decoder.run()?;
    if decoder.out.len() != expected_size {
        return Err(CadError::Malformed(format!(
            "compressed buffer inflates to {} bytes, expected {expected_size}",
            decoder.out.len()
        )));
    }
    let stored = u32::from_be_bytes([
        data[trailer],
        data[trailer + 1],
        data[trailer + 2],
        data[trailer + 3],
    ]);
    if adler32(&decoder.out) != stored {
        return Err(CadError::Malformed(
            "compressed buffer fails its checksum".to_string(),
        ));
    }
    Ok(decoder.out)
}

pub fn adler32(bytes: &[u8]) -> u32 {
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    // 5552 bytes is the most that can be summed before the 32-bit sums need reducing.
    for chunk in bytes.chunks(5552) {
        for &byte in chunk {
            a = a.wrapping_add(u32::from(byte));
            b = b.wrapping_add(a);
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

/// Standard IEEE 802.3 CRC-32 (used by gzip and ZIP).
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Decompresses a raw DEFLATE (RFC 1951) stream and returns `(output, bytes_consumed)`.
fn deflate_raw_consumed(
    data: &[u8],
    expected_size: Option<usize>,
    max_output: usize,
) -> Result<(Vec<u8>, usize), CadError> {
    let cap = max_output.min(Inflate::MAX_OUTPUT);
    let limit = match expected_size {
        Some(n) => {
            if n > cap || n / Inflate::MAX_RATIO > data.len().max(1) {
                return Err(CadError::Malformed(format!(
                    "compressed buffer declares {n} bytes, exceeding safe limit for {} input bytes",
                    data.len()
                )));
            }
            n
        }
        None => data
            .len()
            .saturating_mul(Inflate::MAX_RATIO)
            .min(cap),
    };
    let mut decoder = Decoder::new(data, limit);
    decoder.run()?;
    if let Some(n) = expected_size
        && decoder.out.len() != n
    {
        return Err(CadError::Malformed(format!(
            "compressed buffer inflates to {} bytes, expected {n}",
            decoder.out.len()
        )));
    }
    let consumed = decoder.bytes_consumed();
    Ok((decoder.out, consumed))
}

/// Decompresses a raw DEFLATE (RFC 1951) stream.
pub fn deflate_raw(
    data: &[u8],
    expected_size: Option<usize>,
    max_output: usize,
) -> Result<Vec<u8>, CadError> {
    Ok(deflate_raw_consumed(data, expected_size, max_output)?.0)
}

/// Decompresses a gzip (RFC 1952) byte buffer (single- or multi-member) and validates header
/// CRC (`FHCRC`) plus each member's CRC-32 and ISIZE trailer with no unconsumed trailing bytes.
pub fn gzip(data: &[u8]) -> Result<Vec<u8>, CadError> {
    if data.len() < 18 {
        return Err(CadError::Malformed("gzip buffer is too short".to_string()));
    }
    let mut out_all = Vec::new();
    let mut member_start = 0usize;
    while member_start < data.len() {
        let rem = &data[member_start..];
        if rem.len() < 18 {
            return Err(CadError::Malformed(
                "truncated gzip member or unexpected trailing bytes".to_string(),
            ));
        }
        if rem[0] != 0x1F || rem[1] != 0x8B || rem[2] != 8 {
            return Err(CadError::Malformed(
                "buffer is not a DEFLATE gzip stream".to_string(),
            ));
        }
        let flg = rem[3];
        if (flg & 0xE0) != 0 {
            return Err(CadError::Malformed(
                "gzip header has reserved flag bits set".to_string(),
            ));
        }
        let mut pos = 10usize;
        let max_hdr = rem.len() - 8;
        if (flg & 0x04) != 0 {
            // FEXTRA
            if pos + 2 > max_hdr {
                return Err(CadError::Malformed("truncated gzip FEXTRA".to_string()));
            }
            let xlen = usize::from(u16::from_le_bytes([rem[pos], rem[pos + 1]]));
            pos += 2;
            if pos.checked_add(xlen).is_none_or(|e| e > max_hdr) {
                return Err(CadError::Malformed(
                    "truncated gzip FEXTRA payload".to_string(),
                ));
            }
            pos += xlen;
        }
        if (flg & 0x08) != 0 {
            // FNAME (zero-terminated)
            let end = rem[pos..max_hdr]
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| CadError::Malformed("unterminated gzip FNAME".to_string()))?;
            pos += end + 1;
        }
        if (flg & 0x10) != 0 {
            // FCOMMENT (zero-terminated)
            let end = rem[pos..max_hdr]
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| CadError::Malformed("unterminated gzip FCOMMENT".to_string()))?;
            pos += end + 1;
        }
        if (flg & 0x02) != 0 {
            // FHCRC: low 16 bits of CRC-32 of header bytes up to this field
            if pos + 2 > max_hdr {
                return Err(CadError::Malformed("truncated gzip FHCRC".to_string()));
            }
            let stored_hcrc = u16::from_le_bytes([rem[pos], rem[pos + 1]]);
            let actual_hcrc = (crc32(&rem[..pos]) & 0xFFFF) as u16;
            if stored_hcrc != actual_hcrc {
                return Err(CadError::Malformed("gzip FHCRC mismatch".to_string()));
            }
            pos += 2;
        }
        if pos >= max_hdr {
            return Err(CadError::Malformed("empty gzip DEFLATE payload".to_string()));
        }
        let budget = Inflate::MAX_OUTPUT.saturating_sub(out_all.len());
        let (member_out, consumed) = deflate_raw_consumed(&rem[pos..max_hdr], None, budget)?;
        let trailer = pos
            .checked_add(consumed)
            .ok_or_else(|| CadError::Malformed("gzip trailer offset overflow".to_string()))?;
        if trailer.checked_add(8).is_none_or(|e| e > rem.len()) {
            return Err(CadError::Malformed("truncated gzip trailer".to_string()));
        }
        let expected_crc = u32::from_le_bytes([
            rem[trailer],
            rem[trailer + 1],
            rem[trailer + 2],
            rem[trailer + 3],
        ]);
        let expected_isize = u32::from_le_bytes([
            rem[trailer + 4],
            rem[trailer + 5],
            rem[trailer + 6],
            rem[trailer + 7],
        ]);
        if crc32(&member_out) != expected_crc {
            return Err(CadError::Malformed("gzip CRC-32 mismatch".to_string()));
        }
        if (member_out.len() as u32) != expected_isize {
            return Err(CadError::Malformed(format!(
                "gzip ISIZE mismatch: got {} (mod 2^32 {}), expected {expected_isize}",
                member_out.len(),
                member_out.len() as u32
            )));
        }
        out_all.extend_from_slice(&member_out);
        member_start += trailer + 8;
    }
    Ok(out_all)
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, CadError> {
    let end = off
        .checked_add(2)
        .ok_or_else(|| CadError::Malformed("integer overflow reading u16".to_string()))?;
    let s = buf
        .get(off..end)
        .ok_or_else(|| CadError::Malformed("unexpected EOF reading u16".to_string()))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, CadError> {
    let end = off
        .checked_add(4)
        .ok_or_else(|| CadError::Malformed("integer overflow reading u32".to_string()))?;
    let s = buf
        .get(off..end)
        .ok_or_else(|| CadError::Malformed("unexpected EOF reading u32".to_string()))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Extracts a named entry from a ZIP archive (supports Stored method 0 and DEFLATE method 8).
pub fn zip_extract_member(archive: &[u8], member: &str) -> Result<Vec<u8>, CadError> {
    if archive.len() < 22 {
        return Err(CadError::Malformed("ZIP archive is too short".to_string()));
    }
    let min_eocd = archive.len().saturating_sub(22 + 65_535);
    let mut eocd_pos = None;
    for pos in (min_eocd..=archive.len() - 22).rev() {
        if archive[pos..pos + 4] == [0x50, 0x4B, 0x05, 0x06] {
            let comment_len = usize::from(read_u16_le(archive, pos + 20)?);
            if pos
                .checked_add(22)
                .and_then(|v| v.checked_add(comment_len))
                == Some(archive.len())
            {
                eocd_pos = Some(pos);
                break;
            }
        }
    }
    let eocd = eocd_pos.ok_or_else(|| {
        CadError::Malformed("ZIP End-of-Central-Directory signature not found".to_string())
    })?;
    let disk_num = read_u16_le(archive, eocd + 4)?;
    let cd_disk = read_u16_le(archive, eocd + 6)?;
    let entries_on_disk = read_u16_le(archive, eocd + 8)?;
    let total_entries_u16 = read_u16_le(archive, eocd + 10)?;
    let cd_size_u32 = read_u32_le(archive, eocd + 12)?;
    let cd_offset_u32 = read_u32_le(archive, eocd + 16)?;
    if disk_num != 0 || cd_disk != 0 || entries_on_disk != total_entries_u16 {
        return Err(CadError::Malformed(
            "multi-disk ZIP archives are not supported".to_string(),
        ));
    }
    if total_entries_u16 == 0xFFFF
        || cd_size_u32 == 0xFFFF_FFFF
        || cd_offset_u32 == 0xFFFF_FFFF
    {
        return Err(CadError::Malformed(
            "ZIP64 archives are not supported".to_string(),
        ));
    }
    let total_entries = usize::from(total_entries_u16);
    let cd_size = cd_size_u32 as usize;
    let cd_offset = cd_offset_u32 as usize;
    let cd_end = cd_offset
        .checked_add(cd_size)
        .ok_or_else(|| CadError::Malformed("ZIP central directory overflow".to_string()))?;
    if cd_end > archive.len() {
        return Err(CadError::Malformed(
            "ZIP central directory extends past EOF".to_string(),
        ));
    }

    let target_bytes = member.as_bytes();
    let mut pos = cd_offset;
    for _ in 0..total_entries {
        let name_start = pos
            .checked_add(46)
            .ok_or_else(|| CadError::Malformed("ZIP central directory offset overflow".to_string()))?;
        if name_start > cd_end || archive[pos..pos + 4] != [0x50, 0x4B, 0x01, 0x02] {
            return Err(CadError::Malformed(
                "invalid ZIP central directory entry".to_string(),
            ));
        }
        let gp_flags = read_u16_le(archive, pos + 8)?;
        let method = read_u16_le(archive, pos + 10)?;
        let expected_crc = read_u32_le(archive, pos + 16)?;
        let comp_size_u32 = read_u32_le(archive, pos + 20)?;
        let uncomp_size_u32 = read_u32_le(archive, pos + 24)?;
        let name_len = usize::from(read_u16_le(archive, pos + 28)?);
        let extra_len = usize::from(read_u16_le(archive, pos + 30)?);
        let comment_len = usize::from(read_u16_le(archive, pos + 32)?);
        let local_off_u32 = read_u32_le(archive, pos + 42)?;
        let name_end = name_start
            .checked_add(name_len)
            .ok_or_else(|| CadError::Malformed("ZIP entry name overflow".to_string()))?;
        if name_end > cd_end {
            return Err(CadError::Malformed("truncated ZIP entry name".to_string()));
        }
        let next_pos = name_end
            .checked_add(extra_len)
            .and_then(|v| v.checked_add(comment_len))
            .ok_or_else(|| CadError::Malformed("ZIP entry offset overflow".to_string()))?;
        if next_pos > cd_end {
            return Err(CadError::Malformed("truncated ZIP central directory".to_string()));
        }

        // Compare raw bytes so unrelated CP437/Latin-1 entries do not abort the scan.
        if &archive[name_start..name_end] == target_bytes {
            if (gp_flags & 0x0001) != 0 {
                return Err(CadError::Malformed(format!(
                    "encrypted ZIP entry `{member}` is not supported"
                )));
            }
            if comp_size_u32 == 0xFFFF_FFFF
                || uncomp_size_u32 == 0xFFFF_FFFF
                || local_off_u32 == 0xFFFF_FFFF
            {
                return Err(CadError::Malformed(format!(
                    "ZIP64 entry `{member}` is not supported"
                )));
            }
            let comp_size = comp_size_u32 as usize;
            let uncomp_size = uncomp_size_u32 as usize;
            let local_off = local_off_u32 as usize;
            let local_hdr_end = local_off
                .checked_add(30)
                .ok_or_else(|| CadError::Malformed("ZIP local header offset overflow".to_string()))?;
            if local_hdr_end > archive.len()
                || archive[local_off..local_off + 4] != [0x50, 0x4B, 0x03, 0x04]
            {
                return Err(CadError::Malformed(format!(
                    "invalid ZIP local file header for `{member}`"
                )));
            }
            let l_name_len = usize::from(read_u16_le(archive, local_off + 26)?);
            let l_extra_len = usize::from(read_u16_le(archive, local_off + 28)?);
            let data_start = local_hdr_end
                .checked_add(l_name_len)
                .and_then(|v| v.checked_add(l_extra_len))
                .ok_or_else(|| CadError::Malformed("ZIP local data offset overflow".to_string()))?;
            let data_end = data_start
                .checked_add(comp_size)
                .ok_or_else(|| CadError::Malformed("ZIP data length overflow".to_string()))?;
            if data_end > archive.len() {
                return Err(CadError::Malformed(format!(
                    "ZIP entry `{member}` data extends past EOF"
                )));
            }
            let comp = &archive[data_start..data_end];
            let out = match method {
                0 => {
                    if comp_size != uncomp_size {
                        return Err(CadError::Malformed(format!(
                            "stored ZIP entry `{member}` size mismatch ({comp_size} vs {uncomp_size})"
                        )));
                    }
                    comp.to_vec()
                }
                8 => deflate_raw(comp, Some(uncomp_size), Inflate::MAX_OUTPUT)?,
                other => {
                    return Err(CadError::Malformed(format!(
                        "unsupported ZIP compression method {other} for `{member}`"
                    )));
                }
            };
            if crc32(&out) != expected_crc {
                return Err(CadError::Malformed(format!(
                    "ZIP CRC-32 mismatch for `{member}`"
                )));
            }
            return Ok(out);
        }
        pos = next_pos;
    }

    Err(CadError::Malformed(format!(
        "member `{member}` not found in ZIP archive"
    )))
}

/// Canonical Huffman code as a direct lookup table indexed by the next `max_bits` input bits
/// (DEFLATE packs codes most-significant bit first into a least-significant-bit-first stream,
/// so the table is indexed by bit-reversed codes). Entry: `symbol << 4 | length`, 0 = invalid.
struct Huffman {
    table: Vec<u16>,
    max_bits: usize,
}

impl Huffman {
    fn new(lengths: &[u8]) -> Result<Self, CadError> {
        let mut count = [0isize; 16];
        for &l in lengths {
            let li = usize::from(l);
            if li >= 16 {
                return Err(CadError::Malformed(
                    "compressed buffer: invalid Huffman code length".to_string(),
                ));
            }
            count[li] += 1;
        }
        count[0] = 0;
        let mut max_bits = 15usize;
        while max_bits > 1 && count[max_bits] == 0 {
            max_bits -= 1;
        }
        let mut left: isize = 1;
        for &cnt in &count[1..=15] {
            left = (left << 1) - cnt;
            if left < 0 {
                return Err(CadError::Malformed(
                    "compressed buffer: over-subscribed Huffman code".to_string(),
                ));
            }
        }
        let mut next = [0usize; 16];
        let mut code = 0usize;
        for len in 1..=15 {
            code = (code + count[len - 1] as usize) << 1;
            next[len] = code;
        }
        let mut table = vec![0u16; 1 << max_bits];
        for (symbol, &l) in lengths.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let len = usize::from(l);
            let c = next[len];
            next[len] += 1;
            let mut reversed = 0usize;
            for b in 0..len {
                if (c & (1 << b)) != 0 {
                    reversed |= 1 << (len - 1 - b);
                }
            }
            let entry = ((symbol << 4) | len) as u16;
            let step = 1usize << len;
            let mut i = reversed;
            while i < table.len() {
                table[i] = entry;
                i += step;
            }
        }
        Ok(Self { table, max_bits })
    }
}

struct Decoder<'a> {
    input: &'a [u8],
    pos: usize,
    expected_size: usize,
    bit_buf: u64,
    bit_count: usize,
    /// Zero bits supplied past the end of the input; consuming any of them is an error.
    padded: usize,
    out: Vec<u8>,
}

impl<'a> Decoder<'a> {
    fn new(input: &'a [u8], expected_size: usize) -> Self {
        let init_cap = expected_size
            .min(input.len().saturating_mul(4).max(256))
            .min(1 << 20);
        Self {
            input,
            pos: 0,
            expected_size,
            bit_buf: 0,
            bit_count: 0,
            padded: 0,
            out: Vec::with_capacity(init_cap),
        }
    }

    #[inline(always)]
    fn fill(&mut self, n: usize) {
        while self.bit_count < n {
            if self.pos < self.input.len() {
                self.bit_buf |= u64::from(self.input[self.pos]) << self.bit_count;
                self.pos += 1;
            } else {
                self.padded += 8;
            }
            self.bit_count += 8;
        }
    }

    #[inline(always)]
    fn drop_bits(&mut self, n: usize) -> Result<(), CadError> {
        if self.bit_count < n || self.bit_count - n < self.padded {
            return Err(CadError::Malformed(
                "compressed buffer ends early".to_string(),
            ));
        }
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(())
    }

    #[inline(always)]
    fn bits(&mut self, n: usize) -> Result<usize, CadError> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n);
        let v = (self.bit_buf & ((1u64 << n) - 1)) as usize;
        self.drop_bits(n)?;
        Ok(v)
    }

    #[inline(always)]
    fn symbol(&mut self, h: &Huffman) -> Result<usize, CadError> {
        self.fill(h.max_bits);
        let idx = (self.bit_buf as usize) & (h.table.len() - 1);
        let e = h.table[idx];
        if e == 0 {
            return Err(CadError::Malformed(
                "compressed buffer: invalid Huffman code".to_string(),
            ));
        }
        self.drop_bits(usize::from(e & 15))?;
        Ok(usize::from(e >> 4))
    }

    /// Number of input bytes consumed by the DEFLATE stream (rounded up to the byte boundary
    /// after the final block's end-of-block symbol, subtracting any buffered unread input bytes).
    fn bytes_consumed(&self) -> usize {
        let unread_real_bits = self.bit_count.saturating_sub(self.padded);
        self.pos.saturating_sub(unread_real_bits / 8)
    }

    fn run(&mut self) -> Result<(), CadError> {
        let mut last = false;
        while !last {
            last = self.bits(1)? == 1;
            match self.bits(2)? {
                0 => {
                    // Stored block: skip to the next byte boundary, then LEN / NLEN.
                    self.drop_bits(self.bit_count % 8)?;
                    let len = self.bits(16)?;
                    let nlen = self.bits(16)?;
                    if len != (!nlen & 0xFFFF) {
                        return Err(CadError::Malformed(
                            "compressed buffer: bad stored block".to_string(),
                        ));
                    }
                    if self.out.len() + len > self.expected_size {
                        return Err(CadError::Malformed(
                            "compressed buffer is larger than declared".to_string(),
                        ));
                    }
                    for _ in 0..len {
                        let b = self.bits(8)? as u8;
                        self.out.push(b);
                    }
                }
                1 => {
                    let mut lit = [8u8; 288];
                    lit[144..256].fill(9);
                    lit[256..280].fill(7);
                    let dist = [5u8; 30];
                    let lit_huff = Huffman::new(&lit)?;
                    let dist_huff = Huffman::new(&dist)?;
                    self.block(&lit_huff, &dist_huff)?;
                }
                2 => {
                    let n_lit = self.bits(5)? + 257;
                    let n_dist = self.bits(5)? + 1;
                    let n_code = self.bits(4)? + 4;
                    if n_lit > 286 || n_dist > 30 {
                        return Err(CadError::Malformed(
                            "compressed buffer: bad code counts".to_string(),
                        ));
                    }
                    let mut code_lengths = [0u8; 19];
                    for i in 0..n_code {
                        code_lengths[CODE_LENGTH_ORDER[i]] = self.bits(3)? as u8;
                    }
                    let code_code = Huffman::new(&code_lengths)?;
                    let mut lengths = vec![0u8; n_lit + n_dist];
                    let mut i = 0usize;
                    while i < lengths.len() {
                        let s = self.symbol(&code_code)?;
                        if s < 16 {
                            lengths[i] = s as u8;
                            i += 1;
                            continue;
                        }
                        let (value, rep) = match s {
                            16 => {
                                if i == 0 {
                                    return Err(CadError::Malformed(
                                        "compressed buffer: repeat with no previous length"
                                            .to_string(),
                                    ));
                                }
                                (lengths[i - 1], 3 + self.bits(2)?)
                            }
                            17 => (0u8, 3 + self.bits(3)?),
                            _ => (0u8, 11 + self.bits(7)?),
                        };
                        if i + rep > lengths.len() {
                            return Err(CadError::Malformed(
                                "compressed buffer: too many code lengths".to_string(),
                            ));
                        }
                        lengths[i..i + rep].fill(value);
                        i += rep;
                    }
                    if lengths[256] == 0 {
                        return Err(CadError::Malformed(
                            "compressed buffer: no end-of-block code".to_string(),
                        ));
                    }
                    let lit_huff = Huffman::new(&lengths[..n_lit])?;
                    let dist_huff = Huffman::new(&lengths[n_lit..])?;
                    self.block(&lit_huff, &dist_huff)?;
                }
                _ => {
                    return Err(CadError::Malformed(
                        "compressed buffer: reserved block type".to_string(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn block(&mut self, lit: &Huffman, dist: &Huffman) -> Result<(), CadError> {
        loop {
            let s = self.symbol(lit)?;
            if s < 256 {
                if self.out.len() >= self.expected_size {
                    return Err(CadError::Malformed(
                        "compressed buffer is larger than declared".to_string(),
                    ));
                }
                self.out.push(s as u8);
                continue;
            }
            if s == 256 {
                return Ok(());
            }
            let li = s - 257;
            if li >= 29 {
                return Err(CadError::Malformed(
                    "compressed buffer: invalid length code".to_string(),
                ));
            }
            let len = LENGTH_BASE[li] + self.bits(LENGTH_EXTRA[li])?;
            let di = self.symbol(dist)?;
            if di >= 30 {
                return Err(CadError::Malformed(
                    "compressed buffer: invalid distance code".to_string(),
                ));
            }
            let distance = DIST_BASE[di] + self.bits(DIST_EXTRA[di])?;
            if distance > self.out.len() {
                return Err(CadError::Malformed(
                    "compressed buffer: distance before start".to_string(),
                ));
            }
            if self.out.len() + len > self.expected_size {
                return Err(CadError::Malformed(
                    "compressed buffer is larger than declared".to_string(),
                ));
            }
            let mut from = self.out.len() - distance;
            for _ in 0..len {
                let byte = self.out[from];
                self.out.push(byte);
                from += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stored_deflate(payload: &[u8]) -> Vec<u8> {
        let len = payload.len() as u16;
        let nlen = !len;
        let mut out = vec![0x01]; // final stored block
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    /// Encodes a fixed-Huffman (block type 1) DEFLATE stream with literal-only bytes + EOB.
    fn fixed_huffman_deflate(payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut buf: u64 = 0;
        let mut nbits: usize = 0;
        let mut push_bits = |val: u32, width: usize| {
            buf |= u64::from(val) << nbits;
            nbits += width;
            while nbits >= 8 {
                out.push((buf & 0xFF) as u8);
                buf >>= 8;
                nbits -= 8;
            }
        };
        let rev_bits = |v: u32, width: usize| -> u32 {
            let mut r = 0u32;
            for i in 0..width {
                if (v & (1 << i)) != 0 {
                    r |= 1 << (width - 1 - i);
                }
            }
            r
        };
        push_bits(1, 1); // BFINAL = 1
        push_bits(1, 2); // BTYPE = 01 (fixed Huffman)
        for &b in payload {
            let s = u32::from(b);
            if s <= 143 {
                push_bits(rev_bits(0b0011_0000 + s, 8), 8);
            } else {
                push_bits(rev_bits(0b1_1001_0000 + (s - 144), 9), 9);
            }
        }
        push_bits(rev_bits(0, 7), 7); // symbol 256 (EOB)
        if nbits > 0 {
            out.push((buf & 0xFF) as u8);
        }
        out
    }

    fn make_gzip_opts(
        payload: &[u8],
        deflate_fn: fn(&[u8]) -> Vec<u8>,
        extra: Option<&[u8]>,
        fname: Option<&str>,
        comment: Option<&str>,
        add_fhcrc: bool,
    ) -> Vec<u8> {
        let mut flg = 0u8;
        if extra.is_some() {
            flg |= 0x04;
        }
        if fname.is_some() {
            flg |= 0x08;
        }
        if comment.is_some() {
            flg |= 0x10;
        }
        if add_fhcrc {
            flg |= 0x02;
        }
        let mut gz = vec![0x1F, 0x8B, 8, flg, 0, 0, 0, 0, 0, 255];
        if let Some(ex) = extra {
            gz.extend_from_slice(&(ex.len() as u16).to_le_bytes());
            gz.extend_from_slice(ex);
        }
        if let Some(name) = fname {
            gz.extend_from_slice(name.as_bytes());
            gz.push(0);
        }
        if let Some(c) = comment {
            gz.extend_from_slice(c.as_bytes());
            gz.push(0);
        }
        if add_fhcrc {
            let hcrc = (crc32(&gz) & 0xFFFF) as u16;
            gz.extend_from_slice(&hcrc.to_le_bytes());
        }
        gz.extend_from_slice(&deflate_fn(payload));
        gz.extend_from_slice(&crc32(payload).to_le_bytes());
        gz.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        gz
    }

    fn make_zip_entries(entries: &[(&[u8], &[u8], u16, u16, bool)]) -> Vec<u8> {
        let mut z = Vec::new();
        let mut cd = Vec::new();
        for &(name_b, payload, method, gp_flags, use_fixed_huff) in entries {
            let comp = match method {
                0 => payload.to_vec(),
                8 if use_fixed_huff => fixed_huffman_deflate(payload),
                8 => stored_deflate(payload),
                _ => unreachable!(),
            };
            let crc = crc32(payload);
            let local_off = z.len() as u32;
            z.extend_from_slice(&[0x50, 0x4B, 0x03, 0x04]);
            z.extend_from_slice(&20u16.to_le_bytes());
            z.extend_from_slice(&gp_flags.to_le_bytes());
            z.extend_from_slice(&method.to_le_bytes());
            z.extend_from_slice(&0u32.to_le_bytes());
            z.extend_from_slice(&crc.to_le_bytes());
            z.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            z.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            z.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
            z.extend_from_slice(&0u16.to_le_bytes());
            z.extend_from_slice(name_b);
            z.extend_from_slice(&comp);

            cd.extend_from_slice(&[0x50, 0x4B, 0x01, 0x02]);
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&gp_flags.to_le_bytes());
            cd.extend_from_slice(&method.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&crc.to_le_bytes());
            cd.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&local_off.to_le_bytes());
            cd.extend_from_slice(name_b);
        }
        let cd_off = z.len() as u32;
        let cd_size = cd.len() as u32;
        z.extend_from_slice(&cd);
        z.extend_from_slice(&[0x50, 0x4B, 0x05, 0x06]);
        z.extend_from_slice(&0u16.to_le_bytes());
        z.extend_from_slice(&0u16.to_le_bytes());
        z.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        z.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        z.extend_from_slice(&cd_size.to_le_bytes());
        z.extend_from_slice(&cd_off.to_le_bytes());
        z.extend_from_slice(&0u16.to_le_bytes());
        z
    }

    #[test]
    fn crc32_gzip_and_zip_round_trip() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);

        let payload = b"laminate-physics pure rust inflate check";
        // Gzip with FEXTRA + FNAME + FCOMMENT + FHCRC + fixed-Huffman DEFLATE
        let gz = make_gzip_opts(
            payload,
            fixed_huffman_deflate,
            Some(b"EX"),
            Some("hull.stl"),
            Some("comment"),
            true,
        );
        assert_eq!(Inflate::gzip(&gz).unwrap(), payload);

        // Multi-member gzip concatenation
        let mut multi = gz.clone();
        let p2 = b" + second member";
        multi.extend_from_slice(&make_gzip_opts(p2, stored_deflate, None, None, None, false));
        let mut expected_multi = payload.to_vec();
        expected_multi.extend_from_slice(p2);
        assert_eq!(Inflate::gzip(&multi).unwrap(), expected_multi);

        // Corrupt FHCRC must fail
        let mut bad_hcrc = gz.clone();
        bad_hcrc[10] ^= 0x01; // flip FEXTRA length/data covered by FHCRC
        assert!(Inflate::gzip(&bad_hcrc).is_err());

        // Trailing garbage after valid member must fail
        let mut trailing = gz.clone();
        trailing.extend_from_slice(b"junk");
        assert!(Inflate::gzip(&trailing).is_err());

        // Corrupt payload CRC must fail
        let mut bad_gz = gz.clone();
        let n = bad_gz.len();
        bad_gz[n - 8] ^= 0xFF;
        assert!(Inflate::gzip(&bad_gz).is_err());

        // ZIP: non-UTF-8 preceding entry + Stored & Fixed-Huffman DEFLATE + corrupt CRC + encrypted
        let z_multi = make_zip_entries(&[
            (b"cp437_\x84_skip.txt", b"ignored", 0, 0, false),
            (b"dir/stored.igs", payload, 0, 0, false),
            (b"dir/huff.igs", payload, 8, 0, true),
            (b"dir/enc.igs", payload, 0, 1, false),
        ]);
        assert_eq!(
            Inflate::zip_extract_member(&z_multi, "dir/stored.igs").unwrap(),
            payload
        );
        assert_eq!(
            Inflate::zip_extract_member(&z_multi, "dir/huff.igs").unwrap(),
            payload
        );
        assert!(Inflate::zip_extract_member(&z_multi, "dir/enc.igs").is_err());
        assert!(Inflate::zip_extract_member(&z_multi, "missing.igs").is_err());

        // Corrupt ZIP CRC must fail
        let mut bad_zip = make_zip_entries(&[(b"a.igs", payload, 0, 0, false)]);
        bad_zip[30 + 5] ^= 0xFF; // flip first payload byte
        assert!(Inflate::zip_extract_member(&bad_zip, "a.igs").is_err());
    }
}
