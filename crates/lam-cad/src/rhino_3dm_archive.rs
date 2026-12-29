//! openNURBS 3DM binary archive cursor, chunk framing, and UUIDs (versions 2..=8).

use crate::inflate::Inflate;
use crate::math::V3;
use crate::nurbs::CadError;

/// 16-byte id in the byte order a 3DM archive stores it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Rhino3dmUuid {
    pub lo: u64,
    pub hi: u64,
}

impl Rhino3dmUuid {
    pub const NIL: Self = Self { lo: 0, hi: 0 };

    #[inline]
    pub const fn new(lo: u64, hi: u64) -> Self {
        Self { lo, hi }
    }

    /// From the canonical text form (`60B5DBC5-E660-11d3-BFE4-0010830122F0`). The first three
    /// fields are stored little-endian, the last eight bytes as written.
    pub const fn parse(text: &str) -> Self {
        let raw = text.as_bytes();
        let mut digits = [0u8; 32];
        let mut d_len = 0usize;
        let mut idx = 0usize;
        while idx < raw.len() {
            let c = raw[idx];
            let nib = if c >= b'0' && c <= b'9' {
                Some(c - b'0')
            } else if c >= b'A' && c <= b'F' {
                Some(c - b'A' + 10)
            } else if c >= b'a' && c <= b'f' {
                Some(c - b'a' + 10)
            } else {
                None
            };
            if let Some(v) = nib {
                assert!(d_len < 32, "malformed UUID literal");
                digits[d_len] = v;
                d_len += 1;
            }
            idx += 1;
        }
        assert!(d_len == 32, "malformed UUID literal");

        let mut b = [0u8; 16];
        let mut i = 0usize;
        while i < 16 {
            b[i] = (digits[2 * i] << 4) | digits[2 * i + 1];
            i += 1;
        }
        let file = [
            b[3], b[2], b[1], b[0], b[5], b[4], b[7], b[6], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14], b[15],
        ];
        let mut lo = 0u64;
        let mut hi = 0u64;
        let mut k = 0usize;
        while k < 8 {
            lo |= (file[k] as u64) << (8 * k);
            hi |= (file[8 + k] as u64) << (8 * k);
            k += 1;
        }
        Self { lo, hi }
    }
}

/// Chunk typecodes of the openNURBS archive format.
pub struct Rhino3dmCode;

impl Rhino3dmCode {
    pub const SHORT: u32 = 0x8000_0000;
    pub const CRC: u32 = 0x0000_8000;
    pub const TABLE: u32 = 0x1000_0000;
    pub const RECORD: u32 = 0x2000_0000;
    pub const INTERFACE: u32 = 0x0200_0000;

    pub const END_OF_FILE: u32 = 0x0000_7FFF;
    pub const END_OF_TABLE: u32 = 0xFFFF_FFFF;
    pub const ANONYMOUS: u32 = 0x4000_8000;
    pub const MODEL_ATTRIBUTES: u32 = 0x4000_8002;

    pub const PROPERTIES_TABLE: u32 = Self::TABLE | 0x0014;
    pub const SETTINGS_TABLE: u32 = Self::TABLE | 0x0015;
    pub const LAYER_TABLE: u32 = Self::TABLE | 0x0011;
    pub const OBJECT_TABLE: u32 = Self::TABLE | 0x0013;
    pub const INSTANCE_DEFINITION_TABLE: u32 = Self::TABLE | 0x0021;

    pub const OPEN_NURBS_VERSION: u32 = Self::RECORD | Self::SHORT | 0x0026;
    pub const UNITS_AND_TOLERANCES: u32 = Self::RECORD | Self::CRC | 0x0031;
    pub const LAYER_RECORD: u32 = Self::RECORD | Self::CRC | 0x0050;
    pub const OBJECT_RECORD: u32 = Self::RECORD | Self::CRC | 0x0070;
    pub const INSTANCE_DEFINITION_RECORD: u32 = Self::RECORD | Self::CRC | 0x0076;

    pub const OBJECT_TYPE: u32 = Self::INTERFACE | Self::SHORT | 0x0071;
    pub const OBJECT_ATTRIBUTES: u32 = Self::INTERFACE | Self::CRC | 0x0072;
    pub const OBJECT_END: u32 = Self::INTERFACE | Self::SHORT | 0x007F;

    pub const CLASS_CHUNK: u32 = 0x0002_7FFA;
    pub const CLASS_UUID: u32 = 0x0002_FFFB;
    pub const CLASS_DATA: u32 = 0x0002_FFFC;
}

#[derive(Clone, Copy, Debug)]
pub struct Header {
    pub code: u32,
    pub value: i64,
}

impl Header {
    #[inline]
    pub fn is_short(self) -> bool {
        (self.code & Rhino3dmCode::SHORT) != 0
    }
}

/// Cursor over a 3DM archive: little-endian scalars and length-delimited chunks.
///
/// `limit` is the end of the innermost open chunk, so a damaged or unfamiliar record can never
/// read into its neighbours; `chunk` always leaves the cursor at the end of the chunk it opened.
#[derive(Clone, Copy)]
pub struct Rhino3dmArchive<'a> {
    pub data: &'a [u8],
    pub pos: usize,
    pub limit: usize,
    /// Archive version from the file header: 2, 3, 4, then 50, 60, 70, 80.
    pub version: i64,
    /// Version of openNURBS that wrote the file (0: not stated).
    pub writer: u32,
    /// Chunks open around the cursor. Objects nest (a polycurve holds curves, which may be
    /// polycurves), and every level of the file is a level of recursion in the reader.
    pub depth: usize,
}

impl<'a> Rhino3dmArchive<'a> {
    pub const MAX_DEPTH: usize = 64;

    pub fn new(data: &'a [u8], pos: usize, version: i64) -> Self {
        Self {
            data,
            pos,
            limit: data.len(),
            version,
            writer: 0,
            depth: 0,
        }
    }

    /// `true` when the writer is at least `threshold` (a year-month-day openNURBS version). Files
    /// that do not state a writer are judged by their archive version.
    #[inline]
    pub fn writer_at_least(&self, threshold: u32) -> bool {
        if self.writer == 0 {
            self.version >= 4
        } else {
            self.writer >= threshold
        }
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.limit.saturating_sub(self.pos)
    }

    #[inline(always)]
    fn take<const N: usize>(&mut self) -> Result<[u8; N], CadError> {
        if self.pos.checked_add(N).is_none_or(|end| end > self.limit) {
            return Err(CadError::Malformed(
                "3DM: read past the end of a chunk".to_string(),
            ));
        }
        let bytes: [u8; N] = self.data[self.pos..self.pos + N].try_into().unwrap();
        self.pos += N;
        Ok(bytes)
    }

    pub fn skip(&mut self, n: usize) -> Result<(), CadError> {
        if self.pos.checked_add(n).is_none_or(|end| end > self.limit) {
            return Err(CadError::Malformed(
                "3DM: skip past the end of a chunk".to_string(),
            ));
        }
        self.pos += n;
        Ok(())
    }

    #[inline]
    pub fn u8(&mut self) -> Result<u8, CadError> {
        Ok(self.take::<1>()?[0])
    }

    #[inline]
    pub fn u16(&mut self) -> Result<u16, CadError> {
        Ok(u16::from_le_bytes(self.take::<2>()?))
    }

    #[inline]
    pub fn u32(&mut self) -> Result<u32, CadError> {
        Ok(u32::from_le_bytes(self.take::<4>()?))
    }

    #[inline]
    pub fn i32(&mut self) -> Result<i32, CadError> {
        Ok(i32::from_le_bytes(self.take::<4>()?))
    }

    #[inline]
    pub fn u64(&mut self) -> Result<u64, CadError> {
        Ok(u64::from_le_bytes(self.take::<8>()?))
    }

    #[inline]
    pub fn f32(&mut self) -> Result<f32, CadError> {
        Ok(f32::from_bits(self.u32()?))
    }

    #[inline]
    pub fn f64(&mut self) -> Result<f64, CadError> {
        Ok(f64::from_bits(self.u64()?))
    }

    #[inline]
    pub fn bool(&mut self) -> Result<bool, CadError> {
        Ok(self.u8()? != 0)
    }

    /// Element count of an array about to be read, checked against the bytes actually left.
    pub fn count(&mut self, element_size: usize) -> Result<usize, CadError> {
        let n = self.i32()?;
        if n < 0 || (n as usize) > self.remaining() / element_size.max(1) {
            return Err(CadError::Malformed(format!(
                "3DM: array count {n} does not fit its chunk"
            )));
        }
        Ok(n as usize)
    }

    pub fn doubles(&mut self, n: usize) -> Result<Vec<f64>, CadError> {
        if n > self.remaining() / 8 {
            return Err(CadError::Malformed(
                "3DM: array does not fit its chunk".to_string(),
            ));
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.f64()?);
        }
        Ok(out)
    }

    pub fn double_array(&mut self) -> Result<Vec<f64>, CadError> {
        let n = self.count(8)?;
        self.doubles(n)
    }

    pub fn int_array(&mut self) -> Result<Vec<i32>, CadError> {
        let n = self.count(4)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.i32()?);
        }
        Ok(out)
    }

    pub fn point(&mut self) -> Result<V3, CadError> {
        let x = self.f64()?;
        let y = self.f64()?;
        let z = self.f64()?;
        Ok(V3::new(x, y, z))
    }

    pub fn interval(&mut self) -> Result<(f64, f64), CadError> {
        let a = self.f64()?;
        let b = self.f64()?;
        Ok((a, b))
    }

    pub fn uuid(&mut self) -> Result<Rhino3dmUuid, CadError> {
        let lo = self.u64()?;
        let hi = self.u64()?;
        Ok(Rhino3dmUuid::new(lo, hi))
    }

    pub fn uuid_array(&mut self) -> Result<Vec<Rhino3dmUuid>, CadError> {
        let n = self.count(16)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.uuid()?);
        }
        Ok(out)
    }

    /// UTF-16 string: code-unit count including the terminator, then the code units.
    pub fn string(&mut self) -> Result<String, CadError> {
        let n = self.u32()? as usize;
        if n > self.remaining() / 2 {
            return Err(CadError::Malformed(
                "3DM: string does not fit its chunk".to_string(),
            ));
        }
        let mut units = Vec::with_capacity(n);
        for _ in 0..n {
            units.push(self.u16()?);
        }
        while units.last() == Some(&0) {
            units.pop();
        }
        Ok(String::from_utf16_lossy(&units))
    }

    /// One-byte class version: major in the high nibble.
    pub fn class_version(&mut self) -> Result<(u8, u8), CadError> {
        let v = self.u8()?;
        Ok((v >> 4, v & 15))
    }

    pub fn header(&mut self) -> Result<Header, CadError> {
        let code = self.u32()?;
        if self.version >= 50 {
            return Ok(Header {
                code,
                value: self.u64()? as i64,
            });
        }
        let raw = self.u32()?;
        // Short chunks carry a signed value; long chunks an unsigned length.
        let value = if (code & Rhino3dmCode::SHORT) != 0 {
            i64::from(raw as i32)
        } else {
            i64::from(raw)
        };
        Ok(Header { code, value })
    }

    /// Opens the chunk at the cursor, runs `body` confined to it, and leaves the cursor at its end
    /// whether `body` consumed it or returned an error.
    pub fn chunk<R>(
        &mut self,
        body: impl FnOnce(&mut Self, Header) -> Result<R, CadError>,
    ) -> Result<R, CadError> {
        let h = self.header()?;
        let saved = self.limit;
        let mut end = self.pos;
        if !h.is_short() {
            let Some(len) = u64::try_from(h.value)
                .ok()
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&len| len <= saved - self.pos)
            else {
                return Err(CadError::Malformed(
                    "3DM: chunk runs past its container".to_string(),
                ));
            };
            end = self.pos + len;
        }
        if self.depth >= Self::MAX_DEPTH {
            return Err(CadError::Malformed(format!(
                "3DM: chunks nested more than {} deep",
                Self::MAX_DEPTH
            )));
        }
        self.limit = end;
        self.depth += 1;
        let res = body(self, h);
        self.pos = end;
        self.limit = saved;
        self.depth -= 1;
        res
    }

    pub fn skip_chunk(&mut self) -> Result<(), CadError> {
        self.chunk(|_, _| Ok(()))
    }

    /// A chunk that starts with a 32-bit major and minor version.
    pub fn versioned_chunk<R>(
        &mut self,
        code: u32,
        body: impl FnOnce(&mut Self, i32, i32) -> Result<R, CadError>,
    ) -> Result<R, CadError> {
        self.chunk(|a, h| {
            if h.code != code {
                return Err(CadError::Malformed(format!(
                    "3DM: unexpected chunk {:x}",
                    h.code
                )));
            }
            let major = a.i32()?;
            let minor = a.i32()?;
            body(a, major, minor)
        })
    }

    /// An anonymous chunk holding an array: one-byte version, element count, elements.
    /// `element_size` is the fewest bytes one element takes, so that the count (and whatever the
    /// caller sets aside for it) is bounded by the bytes that are really there.
    pub fn array_chunk<R>(
        &mut self,
        element_size: usize,
        body: impl FnOnce(&mut Self, usize, u8) -> Result<R, CadError>,
    ) -> Result<R, CadError> {
        self.chunk(|a, h| {
            if h.code != Rhino3dmCode::ANONYMOUS {
                return Err(CadError::Malformed(
                    "3DM: expected an array chunk".to_string(),
                ));
            }
            let (major, minor) = a.class_version()?;
            if major != 1 {
                return Err(CadError::UnsupportedFormat(format!(
                    "3DM array version {major}"
                )));
            }
            let n = a.i32()?;
            if n < 0 || (n as usize) > a.remaining() / element_size.max(1) {
                return Err(CadError::Malformed(format!(
                    "3DM: array count {n} does not fit its chunk"
                )));
            }
            body(a, n as usize, minor)
        })
    }

    /// A polymorphic object: class id, then its data. User data that follows is skipped.
    pub fn object<R>(
        &mut self,
        body: impl FnOnce(&mut Self, Rhino3dmUuid) -> Result<R, CadError>,
    ) -> Result<R, CadError> {
        self.chunk(|a, h| {
            if h.code != Rhino3dmCode::CLASS_CHUNK {
                return Err(CadError::Malformed(
                    "3DM: expected an object chunk".to_string(),
                ));
            }
            let id = a.chunk(|a, h| {
                if h.code != Rhino3dmCode::CLASS_UUID {
                    return Err(CadError::Malformed(
                        "3DM: object has no class id".to_string(),
                    ));
                }
                a.uuid()
            })?;
            a.chunk(|a, h| {
                if h.code != Rhino3dmCode::CLASS_DATA {
                    return Err(CadError::Malformed("3DM: object has no data".to_string()));
                }
                body(a, id)
            })
        })
    }

    /// Compressed buffer: declared size, then (when non-empty) a CRC, a method byte, and either the
    /// raw bytes or a chunk holding a zlib stream. `None` when the buffer is empty.
    pub fn compressed_buffer(&mut self, inflate_bytes: bool) -> Result<Option<Vec<u8>>, CadError> {
        self.compressed_buffer_bounded(inflate_bytes, Inflate::MAX_OUTPUT)
    }

    /// Like [`Self::compressed_buffer`], but rejects declared sizes exceeding `max_size` before inflating.
    pub fn compressed_buffer_bounded(
        &mut self,
        inflate_bytes: bool,
        max_size: usize,
    ) -> Result<Option<Vec<u8>>, CadError> {
        let size = self.u32()? as usize;
        if size == 0 {
            return Ok(None);
        }
        if inflate_bytes && size > max_size {
            return Err(CadError::Malformed(format!(
                "3DM: compressed buffer declares {size} bytes, exceeding expected bound {max_size}"
            )));
        }
        self.skip(4)?;
        match self.u8()? {
            0 => {
                if size > self.remaining() {
                    return Err(CadError::Malformed(
                        "3DM: buffer does not fit its chunk".to_string(),
                    ));
                }
                let out = if inflate_bytes {
                    self.data[self.pos..self.pos + size].to_vec()
                } else {
                    Vec::new()
                };
                self.pos += size;
                Ok(Some(out))
            }
            1 => {
                let out = self.chunk(|a, h| {
                    if h.code != Rhino3dmCode::ANONYMOUS || a.remaining() <= 4 {
                        return Err(CadError::Malformed(
                            "3DM: bad compressed buffer".to_string(),
                        ));
                    }
                    if !inflate_bytes {
                        return Ok(Vec::new());
                    }
                    Inflate::zlib(a.data, a.pos..(a.limit - 4), size)
                })?;
                Ok(Some(out))
            }
            _ => Err(CadError::UnsupportedFormat(
                "3DM buffer compression method".to_string(),
            )),
        }
    }
}
