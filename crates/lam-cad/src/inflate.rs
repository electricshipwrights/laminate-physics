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
