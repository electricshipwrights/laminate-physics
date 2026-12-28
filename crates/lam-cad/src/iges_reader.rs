//! IGES 5.x reader: free and trimmed surfaces (128, 120, 122, 118, 108, 143, 144) and manifold
//! solid B-reps (186 / 514 / 510 with the analytic surfaces 190-198), lowered to NURBS faces.

use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::rc::Rc;

use crate::analytic::Analytic;
use crate::math::{Affine, Frame, V3, dot};
use crate::model::{CadEdge, CadFace, CadFormat, CadModel, EdgeGeometry, LengthUnit, TrimSide};
use crate::nurbs::{CadError, NurbsCurve, NurbsSurface};

pub fn read(data: &[u8]) -> Result<CadModel, CadError> {
    let mut reader = IgesReader::new(data);
    reader.parse()?;
    reader.build();
    Ok(reader.model)
}

struct Entry {
    entity_type: i64,
    param_line: i64,
    param_count: i64,
    level: i64,
    matrix: i64,
    blank: i32,
    #[allow(dead_code)]
    subordinate: i32,
    use_flag: i32,
    form: i64,
    label: String,
}

/// A curve entity resolved to NURBS pieces, each used over `[t0, t1]`.
struct Piece {
    curve: NurbsCurve,
    t0: f64,
    t1: f64,
}

impl Piece {
    #[inline]
    fn start(&self) -> V3 {
        self.curve.evaluate(self.t0)
    }

    #[inline]
    fn end(&self) -> V3 {
        self.curve.evaluate(self.t1)
    }
}

struct IgesReader<'a> {
    bytes: &'a [u8],
    entries: HashMap<i64, Entry>,
    order: Vec<i64>,
    param_lines: Vec<usize>,
    param_delim: u8,
    record_delim: u8,
    param_cache: HashMap<i64, Rc<[f64]>>,
    model: CadModel,
    level_index: HashMap<i64, i32>,
    curve_budget: i64,
    blanked: usize,
}

impl<'a> IgesReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            entries: HashMap::new(),
            order: Vec::new(),
            param_lines: Vec::new(),
            param_delim: b',',
            record_delim: b';',
            param_cache: HashMap::new(),
            model: CadModel::new(CadFormat::Iges),
            level_index: HashMap::new(),
            curve_budget: 0,
            blanked: 0,
        }
    }

    // ---- File structure ----

    fn parse(&mut self) -> Result<(), CadError> {
        let mut global: Vec<u8> = Vec::new();
        let mut dir_lines: Vec<usize> = Vec::new();
        let mut i = 0usize;
        let n = self.bytes.len();
        while i < n {
            let mut e = i;
            while e < n && self.bytes[e] != b'\n' && self.bytes[e] != b'\r' {
                e += 1;
            }
            if e - i >= 73 {
                match self.bytes[i + 72] {
                    b'G' => global.extend_from_slice(&self.bytes[i..(i + 72)]),
                    b'D' => dir_lines.push(i),
                    b'P' => self.param_lines.push(i),
                    _ => {} // Start ('S'), Terminate ('T'), etc.
                }
            }
            i = e;
            while i < n && (self.bytes[i] == b'\n' || self.bytes[i] == b'\r') {
                i += 1;
            }
        }
        if dir_lines.len() < 2 || self.param_lines.is_empty() {
            return Err(CadError::Malformed(
                "IGES file has no directory or parameter section".to_string(),
            ));
        }
        self.parse_global(&global);

        let field = |bytes: &[u8], line: usize, k: usize| -> String {
            let s = line + 8 * k;
            String::from_utf8_lossy(&bytes[s..(s + 8)])
                .trim()
                .to_string()
        };

        let mut k = 0usize;
        while k + 1 < dir_lines.len() {
            let a = dir_lines[k];
            let b = dir_lines[k + 1];
            let mut e = Entry {
                entity_type: field(self.bytes, a, 0).parse::<i64>().unwrap_or(0),
                param_line: field(self.bytes, a, 1).parse::<i64>().unwrap_or(0),
                param_count: field(self.bytes, b, 3).parse::<i64>().unwrap_or(1),
                level: field(self.bytes, a, 4).parse::<i64>().unwrap_or(0),
                matrix: field(self.bytes, a, 6).parse::<i64>().unwrap_or(0),
                blank: 0,
                subordinate: 0,
                use_flag: 0,
                form: field(self.bytes, b, 4).parse::<i64>().unwrap_or(0),
                label: field(self.bytes, b, 7),
            };
            let status = field(self.bytes, a, 8);
            if status.len() <= 8 && status.bytes().all(|c| c.is_ascii_digit()) {
                let mut digits = [0i32; 8];
                let pad = 8 - status.len();
                for (idx, ch) in status.bytes().enumerate() {
                    digits[pad + idx] = (ch - b'0') as i32;
                }
                e.blank = digits[0] * 10 + digits[1];
                e.subordinate = digits[2] * 10 + digits[3];
                e.use_flag = digits[4] * 10 + digits[5];
            }
            let seq = (k + 1) as i64; // directory sequence number of the entry's first line
            self.entries.insert(seq, e);
            self.order.push(seq);
            k += 2;
        }
        Ok(())
    }

    /// Splits free-format data into fields, honouring Hollerith strings (`5Hhello`).
    fn tokens<'b>(&self, data: &'b [u8]) -> Vec<&'b [u8]> {
        let mut out: Vec<&'b [u8]> = Vec::new();
        let mut i = 0usize;
        let n = data.len();
        let mut start = 0usize;
        while i < n {
            let c = data[i];
            if c == b'H' {
                // 'H': a string if everything since the field start is a count
                let mut j = start;
                while j < i && data[j] == b' ' {
                    j += 1;
                }
                let mut count = 0usize;
                let mut digits = 0usize;
                let mut ok = j < i;
                while j < i {
                    if data[j].is_ascii_digit() {
                        if count <= n {
                            count = count
                                .saturating_mul(10)
                                .saturating_add((data[j] - b'0') as usize);
                        }
                        digits += 1;
                    } else {
                        ok = false;
                        break;
                    }
                    j += 1;
                }
                if ok && digits > 0 {
                    i = n.min(i.saturating_add(1).saturating_add(count));
                    continue;
                }
            }
            if c == self.param_delim || c == self.record_delim {
                out.push(&data[start..i]);
                start = i + 1;
                if c == self.record_delim {
                    return out;
                }
            }
            i += 1;
        }
        if start < n {
            out.push(&data[start..n]);
        }
        out
    }

    fn hollerith(t: &[u8]) -> String {
        let Some(h) = t.iter().position(|&b| b == b'H') else {
            return String::new();
        };
        String::from_utf8_lossy(&t[(h + 1)..]).into_owned()
    }

    fn parse_global(&mut self, g: &[u8]) {
        // The first two fields define the delimiters themselves.
        let mut i = 0usize;
        if g.len() >= 3 && g[0] == b'1' && g[1] == b'H' {
            self.param_delim = g[2];
            i = 3;
        }
        if i < g.len() && g[i] == self.param_delim {
            i += 1;
        }
        if i + 2 < g.len() && g[i] == b'1' && g[i + 1] == b'H' {
            self.record_delim = g[i + 2];
        }
        let t = self.tokens(g);
        let number = |k: usize| -> Option<f64> { t.get(k).and_then(|tok| Self::parse_number(tok)) };
        let flag = Self::to_int(number(13).unwrap_or(2.0));
        let name = if t.len() > 14 {
            Self::hollerith(t[14])
        } else {
            String::new()
        };
        let unit_from_flag: Option<(&str, f64)> = match flag {
            1 => Some(("in", 0.0254)),
            2 => Some(("mm", 1e-3)),
            4 => Some(("ft", 0.3048)),
            5 => Some(("mi", 1609.344)),
            6 => Some(("m", 1.0)),
            7 => Some(("km", 1e3)),
            8 => Some(("mil", 2.54e-5)),
            9 => Some(("um", 1e-6)),
            10 => Some(("cm", 1e-2)),
            11 => Some(("uin", 2.54e-8)),
            _ => None,
        };
        if let Some((unit, scale)) = unit_from_flag {
            self.model.unit_name = unit.to_string();
            self.model.unit_scale = scale;
        } else if let Some(scale) = LengthUnit::metres_per(&name) {
            self.model.unit_name = name.to_lowercase();
            self.model.unit_scale = scale;
        } else {
            self.model.unit_name = "mm".to_string();
            self.model.unit_scale = 1e-3;
            self.model.warn(format!(
                "IGES units flag {flag} ({name}) is not recognized; assuming millimetres"
            ));
        }
    }

    /// A parameter used as a pointer, index or count. Unbounded counts overflow sums and products;
    /// nothing in a real file is near this bound (directory pointers have seven digits).
    #[inline]
    fn to_int(x: f64) -> i64 {
        const LO: i64 = -(1 << 28);
        const HI: i64 = 1 << 28;
        if !(x > LO as f64) {
            return LO;
        }
        if x >= HI as f64 {
            return HI;
        }
        x as i64
    }

    fn parse_number(t: &[u8]) -> Option<f64> {
        let mut stack = [0u8; 64];
        let mut heap = Vec::new();
        let slice: &[u8] = if t.len() <= stack.len() {
            let mut n = 0usize;
            for &c in t {
                if c != b' ' {
                    stack[n] = if c == b'D' || c == b'd' { b'E' } else { c };
                    n += 1;
                }
            }
            &stack[..n]
        } else {
            heap.reserve(t.len());
            for &c in t {
                if c != b' ' {
                    heap.push(if c == b'D' || c == b'd' { b'E' } else { c });
                }
            }
            &heap
        };
        if slice.is_empty() {
            return None;
        }
        let s = std::str::from_utf8(slice).ok()?.trim_ascii();
        if s.is_empty() {
            return None;
        }
        let v: f64 = s.parse().ok()?;
        v.is_finite().then_some(v)
    }

    /// Numeric parameters of an entity, without the leading entity type (empty fields are 0).
    fn params(&mut self, seq: i64) -> Rc<[f64]> {
        if let Some(cached) = self.param_cache.get(&seq) {
            return Rc::clone(cached);
        }
        let Some((param_line, param_count)) = self
            .entries
            .get(&seq)
            .map(|e| (e.param_line, e.param_count))
        else {
            return Rc::from([] as [f64; 0]);
        };
        if param_line < 1 || (param_line as u64) > (self.param_lines.len() as u64) {
            return Rc::from([] as [f64; 0]);
        }
        let start_line = (param_line - 1) as usize;
        let count = param_count.max(1).min(self.param_lines.len() as i64) as usize;
        let last = self.param_lines.len().min(start_line.saturating_add(count));
        let mut data = Vec::with_capacity(64 * (last - start_line));
        for l in start_line..last {
            let s = self.param_lines[l];
            data.extend_from_slice(&self.bytes[s..(s + 64)]);
        }
        let t = self.tokens(&data);
        let mut out = Vec::with_capacity(t.len().saturating_sub(1));
        for tok in t.iter().skip(1) {
            out.push(Self::parse_number(tok).unwrap_or(0.0));
        }
        let rc: Rc<[f64]> = Rc::from(out);
        self.param_cache.insert(seq, Rc::clone(&rc));
        rc
    }

    #[inline]
    fn entity_type(&self, seq: i64) -> i64 {
        self.entries.get(&seq).map_or(0, |e| e.entity_type)
    }

    fn transform(&mut self, seq: i64) -> Affine {
        let mut m = Affine::IDENTITY;
        let mut at = self.entries.get(&seq).map_or(0, |e| e.matrix);
        let mut depth = 0usize;
        while at != 0 && self.entity_type(at) == 124 && depth < 8 {
            let p = self.params(at);
            if p.len() < 12 {
                break;
            }
            let t = Affine::new(
                V3::new(p[0], p[1], p[2]),
                V3::new(p[4], p[5], p[6]),
                V3::new(p[8], p[9], p[10]),
                V3::new(p[3], p[7], p[11]),
            );
            m = t.composed(m);
            at = self.entries.get(&at).map_or(0, |e| e.matrix);
            depth += 1;
        }
        m
    }

    // ---- Curves ----

    fn curve(&mut self, seq: i64, depth: usize) -> Vec<Piece> {
        if depth >= 8 {
            return Vec::new();
        }
        let Some((entity_type, form)) = self.entries.get(&seq).map(|e| (e.entity_type, e.form))
        else {
            return Vec::new();
        };
        // Composite curves can share members, so nesting alone does not bound the work.
        if self.curve_budget <= 0 {
            if self.curve_budget == 0 {
                self.model.skip(
                    "IGES curve beyond the limit of curve evaluations for a file of this size",
                );
            }
            self.curve_budget = -1;
            return Vec::new();
        }
        self.curve_budget -= 1;

        let p = self.params(seq);
        let m = self.transform(seq);
        match self.curve_inner(entity_type, form, &p, m, depth) {
            Ok(pieces) => pieces,
            Err(err) => {
                self.model
                    .skip(format!("IGES {entity_type} curve ({err})"));
                Vec::new()
            }
        }
    }

    fn curve_inner(
        &mut self,
        entity_type: i64,
        form: i64,
        p: &[f64],
        m: Affine,
        depth: usize,
    ) -> Result<Vec<Piece>, CadError> {
        let whole = |c: NurbsCurve| -> Piece {
            let t = c.transformed(m);
            let (t0, t1) = t.domain();
            Piece { curve: t, t0, t1 }
        };

        match entity_type {
            100 => {
                if p.len() < 7 {
                    return Ok(Vec::new());
                }
                let c = V3::new(p[1], p[2], p[0]);
                let r = ((p[3] - p[1]) * (p[3] - p[1]) + (p[4] - p[2]) * (p[4] - p[2])).sqrt();
                if !(r > 0.0) {
                    return Ok(Vec::new());
                }
                let a0 = (p[4] - p[2]).atan2(p[3] - p[1]);
                let mut a1 = (p[6] - p[2]).atan2(p[5] - p[1]);
                if a1 <= a0 + 1e-12 {
                    a1 += 2.0 * PI;
                }
                let f = Frame::new(
                    c,
                    V3::new(1.0, 0.0, 0.0),
                    V3::new(0.0, 1.0, 0.0),
                    V3::new(0.0, 0.0, 1.0),
                );
                Ok(vec![whole(Analytic::circle(f, r, a0, a1)?)])
            }
            102 => {
                let Some(n) = p.first().map(|&v| Self::to_int(v)) else {
                    return Ok(Vec::new());
                };
                if n < 0 || (p.len() as i64) < n + 1 {
                    return Ok(Vec::new());
                }
                let n = n as usize;
                let mut out = Vec::new();
                for k in 0..n {
                    out.extend(self.curve(Self::to_int(p[1 + k]), depth + 1));
                }
                // The composite's own matrix applies on top of its members'.
                if !m.is_identity() {
                    for pc in &mut out {
                        pc.curve = pc.curve.transformed(m);
                    }
                }
                Ok(out)
            }
            104 => {
                if p.len() < 11
                    || !(form == 1
                        || (p[1] == 0.0 && p[3] == 0.0 && p[4] == 0.0 && p[0] * p[2] > 0.0))
                {
                    self.model.skip(format!("IGES 104 conic (form {form})"));
                    return Ok(Vec::new());
                }
                if !(p[1] == 0.0
                    && p[3] == 0.0
                    && p[4] == 0.0
                    && p[0] != 0.0
                    && p[2] != 0.0
                    && -p[5] / p[0] > 0.0
                    && -p[5] / p[2] > 0.0)
                {
                    self.model
                        .skip("IGES 104 ellipse not in standard position");
                    return Ok(Vec::new());
                }
                let a = (-p[5] / p[0]).sqrt();
                let b = (-p[5] / p[2]).sqrt();
                let a0 = (p[8] / b).atan2(p[7] / a);
                let mut a1 = (p[10] / b).atan2(p[9] / a);
                if a1 <= a0 + 1e-12 {
                    a1 += 2.0 * PI;
                }
                Ok(vec![whole(Analytic::conic_arc(
                    V3::new(0.0, 0.0, p[6]),
                    V3::new(a, 0.0, 0.0),
                    V3::new(0.0, b, 0.0),
                    a0,
                    a1,
                    3,
                )?)])
            }
            106 => {
                if p.len() < 2 {
                    return Ok(Vec::new());
                }
                let ip = Self::to_int(p[0]);
                let n = Self::to_int(p[1]);
                if n < 0 {
                    return Ok(Vec::new());
                }
                let mut pts = Vec::new();
                if ip == 1 {
                    if (p.len() as i64) < 3 + 2 * n {
                        return Ok(Vec::new());
                    }
                    let n = n as usize;
                    pts.reserve(n);
                    for k in 0..n {
                        pts.push(V3::new(p[3 + 2 * k], p[4 + 2 * k], p[2]));
                    }
                } else {
                    let stride: i64 = if ip == 2 { 3 } else { 6 };
                    if (p.len() as i64) < 2 + stride * n {
                        return Ok(Vec::new());
                    }
                    let n = n as usize;
                    let stride = stride as usize;
                    pts.reserve(n);
                    for k in 0..n {
                        pts.push(V3::new(
                            p[2 + stride * k],
                            p[3 + stride * k],
                            p[4 + stride * k],
                        ));
                    }
                }
                let mut clean: Vec<V3> = Vec::with_capacity(pts.len());
                for q in pts {
                    if clean.last() != Some(&q) {
                        clean.push(q);
                    }
                }
                if clean.len() < 2 {
                    return Ok(Vec::new());
                }
                Ok(vec![whole(Analytic::polyline(clean, None, 3)?)])
            }
            110 => {
                if p.len() < 6 {
                    return Ok(Vec::new());
                }
                let a = V3::new(p[0], p[1], p[2]);
                let b = V3::new(p[3], p[4], p[5]);
                if a == b {
                    return Ok(Vec::new());
                }
                Ok(vec![whole(Analytic::line(a, b, 3)?)])
            }
            112 => {
                if p.len() < 4 {
                    return Ok(Vec::new());
                }
                let n = Self::to_int(p[3]);
                if n < 1 || (p.len() as i64) < 4 + (n + 1) + 12 * n {
                    return Ok(Vec::new());
                }
                let n = n as usize;
                let br = &p[4..(4 + n + 1)];
                let mut coeffs = Vec::with_capacity(n);
                for k in 0..n {
                    let o = 4 + n + 1 + 12 * k;
                    coeffs.push((
                        V3::new(p[o], p[o + 4], p[o + 8]),
                        V3::new(p[o + 1], p[o + 5], p[o + 9]),
                        V3::new(p[o + 2], p[o + 6], p[o + 10]),
                        V3::new(p[o + 3], p[o + 7], p[o + 11]),
                    ));
                }
                Ok(vec![whole(Analytic::piecewise_cubic(br, &coeffs, 3)?)])
            }
            126 => {
                if p.len() < 6 {
                    return Ok(Vec::new());
                }
                let k = Self::to_int(p[0]);
                let deg = Self::to_int(p[1]);
                let n_knots = k + deg + 2;
                if k < 1
                    || deg < 1
                    || (p.len() as i64) < 6 + n_knots + (k + 1) + 3 * (k + 1) + 2
                {
                    return Ok(Vec::new());
                }
                let k = k as usize;
                let deg = deg as usize;
                let n_knots = n_knots as usize;
                let knots = p[6..(6 + n_knots)].to_vec();
                let w_off = 6 + n_knots;
                let weights = p[w_off..(w_off + k + 1)].to_vec();
                let c_off = w_off + k + 1;
                let mut ctrl = Vec::with_capacity(k + 1);
                for j in 0..=k {
                    ctrl.push(V3::new(
                        p[c_off + 3 * j],
                        p[c_off + 3 * j + 1],
                        p[c_off + 3 * j + 2],
                    ));
                }
                let c = NurbsCurve::new(deg, knots, ctrl, Some(weights), 3)?.transformed(m);
                let v0 = p[c_off + 3 * (k + 1)];
                let v1 = p[c_off + 3 * (k + 1) + 1];
                let (lo, hi) = c.domain();
                if v1 > v0 {
                    Ok(vec![Piece {
                        curve: c,
                        t0: lo.max(v0),
                        t1: hi.min(v1),
                    }])
                } else {
                    Ok(vec![Piece {
                        curve: c,
                        t0: lo,
                        t1: hi,
                    }])
                }
            }
            _ => {
                self.model.skip(format!("IGES {entity_type} as a curve"));
                Ok(Vec::new())
            }
        }
    }

    /// One NURBS curve for an entity that has to act as a single profile or rail.
    fn single_curve(&mut self, seq: i64) -> Option<NurbsCurve> {
        let pieces = self.curve(seq, 0);
        if pieces.is_empty() {
            return None;
        }
        if pieces.len() == 1 {
            let pc = &pieces[0];
            let (lo, hi) = pc.curve.domain();
            let span = hi - lo;
            if (pc.t0 - lo).abs() <= 1e-12 * span && (pc.t1 - hi).abs() <= 1e-12 * span {
                return Some(pc.curve.clone());
            }
        }
        // Several pieces or a sub-range: fall back to a dense polyline through them.
        let mut pts = Vec::new();
        for pc in &pieces {
            let br = pc.curve.breaks(Some(pc.t0), Some(pc.t1));
            for k in 1..br.len() {
                for j in 0..32 {
                    pts.push(
                        pc.curve
                            .evaluate(br[k - 1] + (br[k] - br[k - 1]) * (j as f64) / 32.0),
                    );
                }
            }
            pts.push(pc.end());
        }
        let mut clean: Vec<V3> = Vec::with_capacity(pts.len());
        for q in pts {
            if clean.last() != Some(&q) {
                clean.push(q);
            }
        }
        self.model.warn(
            "a composite or partial curve used as a surface profile was replaced by a polyline",
        );
        Analytic::polyline(clean, None, 3).ok()
    }

    fn edges(pieces: &[Piece], reversed: bool, dim2: bool) -> Vec<CadEdge> {
        let make = |pc: &Piece| {
            let geom = if dim2 {
                EdgeGeometry::UvCurve(pc.curve.clone())
            } else {
                EdgeGeometry::XyzCurve(pc.curve.clone())
            };
            let mut edge = CadEdge::new(geom);
            edge.t0 = Some(pc.t0);
            edge.t1 = Some(pc.t1);
            edge.reversed = reversed;
            edge
        };
        if reversed {
            pieces.iter().rev().map(make).collect()
        } else {
            pieces.iter().map(make).collect()
        }
    }

    fn samples(pieces: &[Piece]) -> Vec<V3> {
        let mut out = Vec::with_capacity(pieces.len() * 17);
        for pc in pieces {
            for k in 0..=16 {
                out.push(pc.curve.evaluate(pc.t0 + (pc.t1 - pc.t0) * (k as f64) / 16.0));
            }
        }
        out
    }

    // ---- Surfaces ----

    fn point(&mut self, seq: i64) -> Option<V3> {
        let t = self.entity_type(seq);
        if t != 116 && t != 123 {
            return None;
        }
        let p = self.params(seq);
        if p.len() < 3 {
            return None;
        }
        let v = V3::new(p[0], p[1], p[2]);
        let m = self.transform(seq);
        Some(if t == 116 { m.point(v) } else { m.vector(v) })
    }

    /// `boundary`: model-space samples of the face boundary, to size unbounded surfaces.
    fn surface(&mut self, seq: i64, boundary: &[V3]) -> Option<NurbsSurface> {
        let (entity_type, form) = self.entries.get(&seq).map(|e| (e.entity_type, e.form))?;
        let p = self.params(seq);
        let m = self.transform(seq);
        match self.surface_inner(entity_type, form, &p, m, boundary) {
            Ok(s) => s,
            Err(err) => {
                self.model
                    .skip(format!("IGES {entity_type} surface ({err})"));
                None
            }
        }
    }

    fn surface_inner(
        &mut self,
        entity_type: i64,
        form: i64,
        p: &[f64],
        m: Affine,
        boundary: &[V3],
    ) -> Result<Option<NurbsSurface>, CadError> {
        let mut s = match entity_type {
            128 => {
                if p.len() < 9 {
                    return Ok(None);
                }
                let k1 = Self::to_int(p[0]);
                let k2 = Self::to_int(p[1]);
                let m1 = Self::to_int(p[2]);
                let m2 = Self::to_int(p[3]);
                if k1 < 1 || k2 < 1 || m1 < 1 || m2 < 1 {
                    return Ok(None);
                }
                let n_ku = k1 + m1 + 2;
                let n_kv = k2 + m2 + 2;
                let count = (k1 + 1) * (k2 + 1);
                if (p.len() as i64) < 9 + n_ku + n_kv + 4 * count {
                    return Ok(None);
                }
                let k1 = k1 as usize;
                let k2 = k2 as usize;
                let m1 = m1 as usize;
                let m2 = m2 as usize;
                let n_ku = n_ku as usize;
                let n_kv = n_kv as usize;
                let count = count as usize;
                let ku = p[9..(9 + n_ku)].to_vec();
                let kv = p[(9 + n_ku)..(9 + n_ku + n_kv)].to_vec();
                let w_off = 9 + n_ku + n_kv;
                let c_off = w_off + count;
                // The file runs the first index fastest; the model stores `u` major.
                let mut ctrl = vec![V3::ZERO; count];
                let mut w = vec![1.0; count];
                for j in 0..=k2 {
                    for i in 0..=k1 {
                        let src = j * (k1 + 1) + i;
                        let dst = i * (k2 + 1) + j;
                        ctrl[dst] = V3::new(
                            p[c_off + 3 * src],
                            p[c_off + 3 * src + 1],
                            p[c_off + 3 * src + 2],
                        );
                        w[dst] = p[w_off + src];
                    }
                }
                NurbsSurface::new(m1, m2, ku, kv, k1 + 1, k2 + 1, ctrl, Some(w), false, false)?
            }
            120 => {
                if p.len() < 4 {
                    return Ok(None);
                }
                let Some(axis) = self.curve(Self::to_int(p[0]), 0).into_iter().next() else {
                    return Ok(None);
                };
                let Some(profile) = self.single_curve(Self::to_int(p[1])) else {
                    return Ok(None);
                };
                let a = axis.start();
                let b = axis.end();
                if a == b {
                    return Ok(None);
                }
                let a0 = p[2];
                let mut a1 = p[3];
                if a1 <= a0 {
                    a1 += 2.0 * PI;
                }
                if a1 - a0 > 2.0 * PI {
                    a1 = a0 + 2.0 * PI;
                }
                if a0 != 0.0 {
                    // `revolved` starts at the profile itself: turn the profile to the start angle first.
                    let spun = Analytic::revolved(&profile, a, b - a, 0.0, a1 - a0)?;
                    let Some(turn) = Self::rotation(a, b - a, a0) else {
                        return Ok(None);
                    };
                    spun.transformed(turn)
                } else {
                    Analytic::revolved(&profile, a, b - a, 0.0, a1)?
                }
            }
            122 => {
                if p.len() < 4 {
                    return Ok(None);
                }
                let Some(directrix) = self.single_curve(Self::to_int(p[0])) else {
                    return Ok(None);
                };
                // The terminate point is given in the cylinder's own definition space.
                let start = directrix.evaluate(directrix.domain().0);
                Analytic::extruded(&directrix, V3::new(p[1], p[2], p[3]) - start, (0.0, 1.0))?
            }
            118 => {
                if p.len() < 3 {
                    return Ok(None);
                }
                let Some(c0) = self.single_curve(Self::to_int(p[0])) else {
                    return Ok(None);
                };
                let Some(mut c1) = self.single_curve(Self::to_int(p[1])) else {
                    return Ok(None);
                };
                if Self::to_int(p[2]) == 1 {
                    let (d0, d1) = c1.domain();
                    let knots: Vec<f64> = c1.knots.iter().rev().map(|&k| d0 + d1 - k).collect();
                    let ctrl: Vec<V3> = c1.ctrl.iter().copied().rev().collect();
                    let weights: Vec<f64> = c1.weights.iter().copied().rev().collect();
                    c1 = NurbsCurve::new(c1.degree, knots, ctrl, Some(weights), 3)?;
                }
                if form == 0 {
                    self.model
                        .warn("ruled surface by arc length was read as ruled by parameter");
                }
                Analytic::ruled(&c0, &c1)?
            }
            108 => {
                if p.len() < 4 {
                    return Ok(None);
                }
                let n = V3::new(p[0], p[1], p[2]);
                let l2 = dot(n, n);
                if !(l2 > 0.0) {
                    return Ok(None);
                }
                let f = Frame::from_axis(n * (p[3] / l2), n, None);
                let inv = m.inverse();
                let local_boundary: Vec<V3> = boundary
                    .iter()
                    .map(|&pt| inv.map_or(pt, |im| im.point(pt)))
                    .collect();
                Analytic::bounded_plane(f, &local_boundary, 0.05)?
            }
            190 => {
                if p.len() < 2 {
                    return Ok(None);
                }
                let Some(o) = self.point(Self::to_int(p[0])) else {
                    return Ok(None);
                };
                let Some(n) = self.point(Self::to_int(p[1])) else {
                    return Ok(None);
                };
                let r = if p.len() >= 3 && p[2] != 0.0 {
                    self.point(Self::to_int(p[2]))
                } else {
                    None
                };
                Analytic::bounded_plane(Frame::from_axis(o, n, r), boundary, 0.05)?
            }
            192 => {
                if p.len() < 3 {
                    return Ok(None);
                }
                let Some(o) = self.point(Self::to_int(p[0])) else {
                    return Ok(None);
                };
                let Some(ax) = self.point(Self::to_int(p[1])) else {
                    return Ok(None);
                };
                let r = if p.len() >= 4 && p[3] != 0.0 {
                    self.point(Self::to_int(p[3]))
                } else {
                    None
                };
                Analytic::bounded_cylinder(Frame::from_axis(o, ax, r), p[2], boundary, 0.05)?
            }
            194 => {
                if p.len() < 4 {
                    return Ok(None);
                }
                let Some(o) = self.point(Self::to_int(p[0])) else {
                    return Ok(None);
                };
                let Some(ax) = self.point(Self::to_int(p[1])) else {
                    return Ok(None);
                };
                let r = if p.len() >= 5 && p[4] != 0.0 {
                    self.point(Self::to_int(p[4]))
                } else {
                    None
                };
                Analytic::bounded_cone(
                    Frame::from_axis(o, ax, r),
                    p[2],
                    p[3] * PI / 180.0,
                    boundary,
                    0.05,
                )?
            }
            196 => {
                if p.len() < 2 {
                    return Ok(None);
                }
                let Some(o) = self.point(Self::to_int(p[0])) else {
                    return Ok(None);
                };
                let ax = if p.len() >= 3 && p[2] != 0.0 {
                    self.point(Self::to_int(p[2]))
                } else {
                    None
                };
                let r = if p.len() >= 4 && p[3] != 0.0 {
                    self.point(Self::to_int(p[3]))
                } else {
                    None
                };
                Analytic::sphere(
                    Frame::from_axis(o, ax.unwrap_or(V3::new(0.0, 0.0, 1.0)), r),
                    p[1],
                )?
            }
            198 => {
                if p.len() < 4 {
                    return Ok(None);
                }
                let Some(o) = self.point(Self::to_int(p[0])) else {
                    return Ok(None);
                };
                let Some(ax) = self.point(Self::to_int(p[1])) else {
                    return Ok(None);
                };
                let r = if p.len() >= 5 && p[4] != 0.0 {
                    self.point(Self::to_int(p[4]))
                } else {
                    None
                };
                Analytic::torus(Frame::from_axis(o, ax, r), p[2], p[3])?
            }
            _ => {
                self.model.skip(format!("IGES {entity_type} surface"));
                return Ok(None);
            }
        };

        if entity_type < 190 || entity_type == 108 {
            s = s.transformed(m);
        }
        if matches!(entity_type, 128 | 122 | 118 | 120) {
            s.detect_closure(1e-7);
        }
        Ok(Some(s))
    }

    fn rotation(point: V3, axis: V3, angle: f64) -> Option<Affine> {
        let f = Frame::from_axis(point, axis, None);
        let c = angle.cos();
        let s = angle.sin();
        let local = Affine::new(
            V3::new(c, -s, 0.0),
            V3::new(s, c, 0.0),
            V3::new(0.0, 0.0, 1.0),
            V3::ZERO,
        );
        let to_world = f.affine();
        let back = to_world.inverse()?;
        Some(to_world.composed(local).composed(back))
    }

    // ---- Faces ----

    fn layer(&mut self, level: i64) -> i32 {
        if let Some(&idx) = self.level_index.get(&level) {
            return idx;
        }
        let idx = self.model.layers.len() as i32;
        self.model.layers.push(format!("Level {level}"));
        self.level_index.insert(level, idx);
        idx
    }

    /// `placement`: the matrices of the face entity and of the shell and solid around it. They
    /// apply on top of the matrices of the surface and curves underneath, which those already carry.
    fn emit(&mut self, face_in: CadFace, seq: i64, placement: Affine) {
        let mut face = face_in.transformed(placement);
        if let Some((label, level)) = self.entries.get(&seq).map(|e| (e.label.clone(), e.level)) {
            face.name = label;
            face.layer = self.layer(level);
        }
        face.source_id = seq;
        self.model.add_face(face);
    }

    /// Entity 142 (curve on a parametric surface) as one trim loop.
    fn loop142(&mut self, seq: i64, surface_type: i64) -> (Vec<CadEdge>, Vec<V3>) {
        let p = self.params(seq);
        if self.entity_type(seq) != 142 || p.len() < 5 {
            return (Vec::new(), Vec::new());
        }
        let b_ptr = Self::to_int(p[2]);
        let c_ptr = Self::to_int(p[3]);
        let pref = Self::to_int(p[4]);
        let model3 = if c_ptr != 0 {
            self.curve(c_ptr, 0)
        } else {
            Vec::new()
        };
        // Parameter-space curves are only trusted on B-spline surfaces, whose parameters are
        // unambiguous; every analytic surface is re-parameterized on the way in.
        if surface_type == 128 && b_ptr != 0 && (pref != 2 || model3.is_empty()) {
            let uv = self.curve(b_ptr, 0);
            if !uv.is_empty() {
                return (Self::edges(&uv, false, true), Self::samples(&model3));
            }
        }
        (Self::edges(&model3, false, false), Self::samples(&model3))
    }

    fn face144(&mut self, seq: i64) {
        let p = self.params(seq);
        if p.len() < 4 {
            return;
        }
        let s_ptr = Self::to_int(p[0]);
        let n1 = Self::to_int(p[1]);
        let n2 = Self::to_int(p[2]);
        let outer_ptr = Self::to_int(p[3]);
        let s_type = self.entity_type(s_ptr);
        let mut loops: Vec<Vec<CadEdge>> = Vec::new();
        let mut boundary: Vec<V3> = Vec::new();
        let mut pointers: Vec<i64> = Vec::new();
        if n1 != 0 && outer_ptr != 0 {
            pointers.push(outer_ptr);
        }
        if n2 > 0 && (p.len() as i64) >= 4 + n2 {
            let n2 = n2 as usize;
            pointers.extend((0..n2).map(|k| Self::to_int(p[4 + k])));
        }
        for ptr in pointers {
            let (es, smp) = self.loop142(ptr, s_type);
            if !es.is_empty() {
                loops.push(es);
            }
            boundary.extend(smp);
        }
        let Some(s) = self.surface(s_ptr, &boundary) else {
            return;
        };
        let mut face = CadFace::new(s);
        face.natural_outer = n1 == 0 && !loops.is_empty();
        face.loops = loops;
        let placement = self.transform(seq);
        self.emit(face, seq, placement);
    }

    fn face143(&mut self, seq: i64) {
        let p = self.params(seq);
        if p.len() < 3 {
            return;
        }
        let s_ptr = Self::to_int(p[1]);
        let n = Self::to_int(p[2]);
        if n < 0 || (p.len() as i64) < 3 + n {
            return;
        }
        let n = n as usize;
        let mut loops: Vec<Vec<CadEdge>> = Vec::new();
        let mut boundary: Vec<V3> = Vec::new();
        for k in 0..n {
            let b_seq = Self::to_int(p[3 + k]);
            let b = self.params(b_seq);
            if self.entity_type(b_seq) != 141 || b.len() < 4 {
                continue;
            }
            let count = Self::to_int(b[3]).max(0);
            let mut es: Vec<CadEdge> = Vec::new();
            let mut at: i64 = 4;
            for _ in 0..count {
                if at + 2 >= (b.len() as i64) {
                    break;
                }
                let au = at as usize;
                let pieces = self.curve(Self::to_int(b[au]), 0);
                es.extend(Self::edges(&pieces, Self::to_int(b[au + 1]) == 2, false));
                boundary.extend(Self::samples(&pieces));
                at += 3 + Self::to_int(b[au + 2]).max(0);
            }
            if !es.is_empty() {
                loops.push(es);
            }
        }
        let Some(s) = self.surface(s_ptr, &boundary) else {
            return;
        };
        let mut face = CadFace::new(s);
        face.loops = loops;
        let placement = self.transform(seq);
        self.emit(face, seq, placement);
    }

    fn vertex(&mut self, list_seq: i64, index: i64) -> Option<V3> {
        if self.entity_type(list_seq) != 502 {
            return None;
        }
        let p = self.params(list_seq);
        if index < 1 || (p.len() as i64) < 1 + 3 * index {
            return None;
        }
        let idx = index as usize;
        let v = V3::new(p[3 * idx - 2], p[3 * idx - 1], p[3 * idx]);
        Some(self.transform(list_seq).point(v))
    }

    /// Entity 510 (face of a B-rep). `flip`: the shell uses the face against its surface normal.
    fn face510(&mut self, seq: i64, flip: bool, body: i32, oriented: bool, placement: Affine) {
        let p = self.params(seq);
        if self.entity_type(seq) != 510 || p.len() < 3 {
            return;
        }
        let s_ptr = Self::to_int(p[0]);
        let n = Self::to_int(p[1]);
        if n < 0 || (p.len() as i64) < 3 + n {
            return;
        }
        let n = n as usize;
        let mut loops: Vec<Vec<CadEdge>> = Vec::new();
        let mut boundary: Vec<V3> = Vec::new();
        for k in 0..n {
            let lp_seq = Self::to_int(p[3 + k]);
            let lp = self.params(lp_seq);
            if self.entity_type(lp_seq) != 508 {
                continue;
            }
            let Some(count) = lp.first().map(|&v| Self::to_int(v).max(0)) else {
                continue;
            };
            let mut es: Vec<CadEdge> = Vec::new();
            let mut at: i64 = 1;
            for _ in 0..count {
                if at + 3 >= (lp.len() as i64) {
                    break;
                }
                let au = at as usize;
                let kind = Self::to_int(lp[au]);
                let list = Self::to_int(lp[au + 1]);
                let index = Self::to_int(lp[au + 2]);
                let same_sense = Self::to_int(lp[au + 3]) != 0;
                let n_param = if at + 4 < (lp.len() as i64) {
                    Self::to_int(lp[au + 4]).max(0)
                } else {
                    0
                };
                at += 5 + 2 * n_param;
                if kind != 0 || self.entity_type(list) != 504 {
                    continue;
                }
                let el = self.params(list);
                let o = 1 + 5 * (index - 1);
                if index < 1 || o + 4 >= (el.len() as i64) {
                    continue;
                }
                let ou = o as usize;
                let pieces = self.curve(Self::to_int(el[ou]), 0);
                if pieces.is_empty() {
                    continue;
                }
                let mut used = Self::edges(&pieces, !same_sense, false);
                let v0 = self.vertex(Self::to_int(el[ou + 1]), Self::to_int(el[ou + 2]));
                let v1 = self.vertex(Self::to_int(el[ou + 3]), Self::to_int(el[ou + 4]));
                // `edges` reverses the piece order for a reversed use: index by the curve's own order.
                let first_idx = if same_sense { 0 } else { used.len() - 1 };
                let last_idx = if same_sense { used.len() - 1 } else { 0 };
                used[first_idx].start_vertex = v0;
                used[last_idx].end_vertex = v1;
                let edge_key = list * 100_000 + index;
                for edge in &mut used {
                    edge.edge_key = Some(edge_key);
                }
                es.extend(used);
                boundary.extend(Self::samples(&pieces));
            }
            if !es.is_empty() {
                loops.push(es);
            }
        }
        let Some(s) = self.surface(s_ptr, &boundary) else {
            return;
        };
        let mut face = CadFace::new(s);
        face.loops = loops;
        face.flip = flip;
        face.body = body;
        face.oriented = oriented;
        face.trim_side = TrimSide::LeftInUv;
        let m = placement.composed(self.transform(seq));
        self.emit(face, seq, m);
    }

    fn shell(&mut self, seq: i64, reversed: bool, body: i32, placement: Affine) {
        let p = self.params(seq);
        if self.entity_type(seq) != 514 {
            return;
        }
        let Some(n) = p.first().map(|&v| Self::to_int(v)) else {
            return;
        };
        if n < 0 || (p.len() as i64) < 1 + 2 * n {
            return;
        }
        let n = n as usize;
        let closed = self.entries.get(&seq).is_some_and(|e| e.form == 1);
        let m = placement.composed(self.transform(seq));
        for k in 0..n {
            let agrees = Self::to_int(p[2 + 2 * k]) != 0;
            self.face510(Self::to_int(p[1 + 2 * k]), agrees == reversed, body, closed, m);
        }
    }

    fn build(&mut self) {
        // Whatever another entity uses as its base surface, boundary or member is not a face of its own.
        let mut used: HashSet<i64> = HashSet::new();
        let mut shells_in_solids: HashSet<i64> = HashSet::new();
        let mut faces_in_shells: HashSet<i64> = HashSet::new();
        let mut in_subfigure: HashSet<i64> = HashSet::new();
        self.curve_budget = 4096 + 64 * (self.order.len() as i64);

        for idx in 0..self.order.len() {
            let seq = self.order[idx];
            let t = self.entity_type(seq);
            if t == 308 {
                // Subfigure definition: depth, name, member count, members.
                let p = self.params(seq);
                if p.len() >= 3 {
                    let n = Self::to_int(p[2]);
                    if n >= 0 && (p.len() as i64) >= 3 + n {
                        for k in 0..(n as usize) {
                            in_subfigure.insert(Self::to_int(p[3 + k]));
                        }
                    }
                }
            } else if t == 144 {
                let p = self.params(seq);
                if let Some(&s) = p.first() {
                    used.insert(Self::to_int(s));
                }
            } else if t == 143 {
                let p = self.params(seq);
                if p.len() >= 2 {
                    used.insert(Self::to_int(p[1]));
                }
            } else if t == 510 {
                let p = self.params(seq);
                if let Some(&s) = p.first() {
                    used.insert(Self::to_int(s));
                }
            } else if t == 514 {
                let p = self.params(seq);
                if let Some(&first) = p.first() {
                    let n = Self::to_int(first);
                    if n >= 0 && (p.len() as i64) >= 1 + 2 * n {
                        for k in 0..(n as usize) {
                            faces_in_shells.insert(Self::to_int(p[1 + 2 * k]));
                        }
                    }
                }
            } else if t == 186 {
                let p = self.params(seq);
                if p.len() >= 3 {
                    shells_in_solids.insert(Self::to_int(p[0]));
                    let n = Self::to_int(p[2]);
                    if n >= 0 && (p.len() as i64) >= 3 + 2 * n {
                        for k in 0..(n as usize) {
                            shells_in_solids.insert(Self::to_int(p[3 + 2 * k]));
                        }
                    }
                }
            } else if t == 140 {
                let p = self.params(seq);
                if p.len() >= 5 {
                    used.insert(Self::to_int(p[4]));
                }
            }
        }

        let mut body: i32 = 0;
        for idx in 0..self.order.len() {
            let seq = self.order[idx];
            let Some((entity_type, use_flag, blank, form)) = self
                .entries
                .get(&seq)
                .map(|e| (e.entity_type, e.use_flag, e.blank, e.form))
            else {
                continue;
            };
            // Instances of subfigures (blocks) are not expanded: say so instead of dropping them.
            if matches!(entity_type, 408 | 412 | 414) {
                self.model
                    .skip(format!("IGES {entity_type} subfigure instance"));
                continue;
            }
            // Annotation, definition and 2D parametric entities are not model geometry.
            if matches!(use_flag, 1 | 2 | 5) {
                continue;
            }
            let is_shape = matches!(
                entity_type,
                186 | 514 | 510 | 144 | 143 | 128 | 120 | 122 | 118 | 108 | 114 | 140
            );
            // The members of a subfigure exist only where an instance places them, and instances
            // are not expanded: emitting the definition would put it where the model has nothing.
            if in_subfigure.contains(&seq) {
                if is_shape {
                    self.model
                        .skip(format!("IGES {entity_type} inside a subfigure definition"));
                }
                continue;
            }
            // Blanked entities are hidden in the sending system; like hidden 3DM objects, left out.
            if blank == 1
                && is_shape
                && !used.contains(&seq)
                && !shells_in_solids.contains(&seq)
                && !faces_in_shells.contains(&seq)
            {
                self.blanked += 1;
                continue;
            }
            match entity_type {
                186 => {
                    let p = self.params(seq);
                    if p.len() < 2 {
                        continue;
                    }
                    let m = self.transform(seq);
                    self.shell(Self::to_int(p[0]), Self::to_int(p[1]) == 0, body, m);
                    if p.len() >= 3 {
                        let n = Self::to_int(p[2]);
                        if n >= 0 && (p.len() as i64) >= 3 + 2 * n {
                            // Void shells bound the solid from inside: their outward is the solid's inward.
                            for k in 0..(n as usize) {
                                self.shell(
                                    Self::to_int(p[3 + 2 * k]),
                                    Self::to_int(p[4 + 2 * k]) != 0,
                                    body,
                                    m,
                                );
                            }
                        }
                    }
                    body = body.saturating_add(1);
                }
                514 if !shells_in_solids.contains(&seq) => {
                    self.shell(seq, false, body, Affine::IDENTITY);
                    body = body.saturating_add(1);
                }
                510 if !faces_in_shells.contains(&seq) => {
                    self.face510(seq, false, -1, false, Affine::IDENTITY);
                }
                144 => {
                    self.face144(seq);
                }
                143 => {
                    self.face143(seq);
                }
                128 | 120 | 122 | 118 => {
                    if used.contains(&seq) {
                        continue;
                    }
                    if let Some(s) = self.surface(seq, &[]) {
                        self.emit(CadFace::new(s), seq, Affine::IDENTITY);
                    }
                }
                108 if form == 1 && !used.contains(&seq) => {
                    let p = self.params(seq);
                    if p.len() < 5 || Self::to_int(p[4]) == 0 {
                        continue;
                    }
                    let pieces = self.curve(Self::to_int(p[4]), 0);
                    if pieces.is_empty() {
                        continue;
                    }
                    let smp = Self::samples(&pieces);
                    let Some(s) = self.surface(seq, &smp) else {
                        continue;
                    };
                    let mut face = CadFace::new(s);
                    face.loops = vec![Self::edges(&pieces, false, false)];
                    self.emit(face, seq, Affine::IDENTITY);
                }
                114 | 140 => {
                    if !used.contains(&seq) {
                        self.model.skip(format!("IGES {entity_type} surface"));
                    }
                }
                _ => {}
            }
        }

        if self.blanked > 0 {
            let suffix = if self.blanked == 1 { "y" } else { "ies" };
            self.model.warn(format!(
                "{} blanked (hidden) IGES entit{suffix} left out",
                self.blanked
            ));
        }
        if self.model.faces.is_empty() {
            self.model.warn("no surfaces found in the IGES file");
        }
    }
}
