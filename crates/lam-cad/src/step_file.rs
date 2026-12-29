//! ISO 10303-21 ("Part 21") STEP physical file lexer, entity index, and on-demand record parser.

use std::collections::HashMap;

use crate::nurbs::CadError;

/// One parameter of an ISO 10303-21 ("Part 21") entity instance.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum StepValue {
    /// `$`
    Null,
    /// `*`
    Derived,
    Int(i64),
    Real(f64),
    Str(String),
    /// `.NAME.`, stored without the dots.
    Enumeration(String),
    /// `#123`
    Ref(i64),
    List(Vec<StepValue>),
    /// `KEYWORD(...)`, for example `LENGTH_MEASURE(25.4)`.
    Typed(String, Vec<StepValue>),
}

impl StepValue {
    pub fn as_ref_id(&self) -> Option<i64> {
        if let Self::Ref(i) = *self {
            Some(i)
        } else {
            None
        }
    }

    pub fn as_double(&self) -> Option<f64> {
        match self {
            Self::Real(d) => Some(*d),
            Self::Int(i) => Some(*i as f64),
            Self::Typed(_, a) => a.first()?.as_double(),
            _ => None,
        }
    }

    pub fn as_int(&self) -> Option<i64> {
        match *self {
            Self::Int(i) => Some(i),
            Self::Real(d) if d == d.round() && d.abs() < 1e15 => Some(d as i64),
            _ => None,
        }
    }

    pub fn as_list(&self) -> Option<&[StepValue]> {
        if let Self::List(l) = self {
            Some(l)
        } else {
            None
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        if let Self::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }

    pub fn as_name(&self) -> Option<&str> {
        if let Self::Enumeration(s) = self {
            Some(s)
        } else {
            None
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self.as_name() {
            Some("T") => Some(true),
            Some("F") => Some(false),
            _ => None,
        }
    }

    pub fn refs(&self) -> Vec<i64> {
        self.as_list()
            .map(|l| l.iter().filter_map(Self::as_ref_id).collect())
            .unwrap_or_default()
    }

    pub fn doubles(&self) -> Vec<f64> {
        self.as_list()
            .map(|l| l.iter().filter_map(Self::as_double).collect())
            .unwrap_or_default()
    }
}

/// A parsed entity instance: one part for `#1 = NAME(...)`, several for the complex form
/// `#1 = (A(...) B(...))`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StepRecord {
    pub parts: Vec<(String, Vec<StepValue>)>,
}

impl StepRecord {
    /// Keyword of a simple instance; empty for a complex one.
    pub fn name(&self) -> &str {
        if self.parts.len() == 1 {
            &self.parts[0].0
        } else {
            ""
        }
    }

    pub fn args(&self, part: &str) -> Option<&[StepValue]> {
        for (name, args) in &self.parts {
            if name == part {
                return Some(args);
            }
        }
        None
    }

    pub fn has(&self, part: &str) -> bool {
        self.parts.iter().any(|(name, _)| name == part)
    }
}

/// Index over the entity instances of a Part 21 file. Instances are parsed on demand.
pub(crate) struct StepFile {
    bytes: Vec<u8>,
    /// Instance ids in file order.
    ids: Vec<i64>,
    slot: HashMap<i64, usize>,
    starts: Vec<usize>,
    ends: Vec<usize>,
    /// Keyword code per instance (`-1`: complex).
    code: Vec<i32>,
    names: Vec<String>,
    code_of: HashMap<String, i32>,
    members: Vec<Vec<i64>>,
    complex_ids: Vec<i64>,
    complex_cache: HashMap<i64, StepRecord>,
}

impl StepFile {
    const POW10: [f64; 23] = [
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
        1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
    ];

    pub fn new(data: &[u8]) -> Result<Self, CadError> {
        let bytes = data.to_vec();
        let mut ids: Vec<i64> = Vec::new();
        let mut slot: HashMap<i64, usize> = HashMap::new();
        let mut starts: Vec<usize> = Vec::new();
        let mut ends: Vec<usize> = Vec::new();
        let mut code: Vec<i32> = Vec::new();
        let mut names: Vec<String> = Vec::new();
        let mut code_of: HashMap<String, i32> = HashMap::new();
        let mut members: Vec<Vec<i64>> = Vec::new();
        let mut complex_ids: Vec<i64> = Vec::new();
        let mut hashed: HashMap<u64, i32> = HashMap::new();

        let p = bytes.as_slice();
        let n = p.len();
        let mut i = 0usize;
        // Statement by statement; quotes and comments can hold any character.
        while i < n {
            Self::skip_space(p, &mut i, n);
            if i >= n {
                break;
            }
            let mut id: i64 = -1;
            let mut start: usize = 0;
            let mut kw: i32 = -2;
            if p[i] == b'#' {
                let mut j = i + 1;
                let mut v: i64 = 0;
                let mut digits = 0usize;
                while j < n && p[j].is_ascii_digit() && digits < 18 {
                    v = v * 10 + (p[j] - b'0') as i64;
                    j += 1;
                    digits += 1;
                }
                Self::skip_space(p, &mut j, n);
                if digits > 0 && j < n && p[j] == b'=' {
                    j += 1;
                    Self::skip_space(p, &mut j, n);
                    id = v;
                    start = j;
                    if j < n && p[j] == b'(' {
                        kw = -1;
                    } else {
                        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                        let mut k = j;
                        while k < n && Self::is_keyword(p[k]) {
                            h = (h ^ (p[k].to_ascii_uppercase() as u64))
                                .wrapping_mul(0x0000_0100_0000_01B3);
                            k += 1;
                        }
                        if k > j {
                            if let Some(&c) = hashed.get(&h)
                                && names[c as usize].as_bytes().eq_ignore_ascii_case(&p[j..k])
                            {
                                kw = c;
                            } else {
                                let s = String::from_utf8_lossy(&p[j..k]).to_ascii_uppercase();
                                if let Some(&existing) = code_of.get(&s) {
                                    kw = existing;
                                } else {
                                    let c = names.len() as i32;
                                    names.push(s.clone());
                                    code_of.insert(s, c);
                                    members.push(Vec::new());
                                    hashed.insert(h, c);
                                    kw = c;
                                }
                            }
                        }
                    }
                    i = j;
                }
            }
            // To the terminating ';'.
            while i < n {
                let c = p[i];
                if c == b';' {
                    break;
                }
                if c == b'\'' {
                    // Quoted string; a doubled quote re-enters at once.
                    i += 1;
                    while i < n && p[i] != b'\'' {
                        i += 1;
                    }
                } else if c == b'/' && i + 1 < n && p[i + 1] == b'*' {
                    i += 2;
                    while i + 1 < n && !(p[i] == b'*' && p[i + 1] == b'/') {
                        i += 1;
                    }
                    i += 1;
                }
                i += 1;
            }
            if id >= 0 && kw != -2 && !slot.contains_key(&id) {
                slot.insert(id, ids.len());
                ids.push(id);
                starts.push(start);
                ends.push(i.min(n));
                code.push(kw);
                if kw >= 0 {
                    members[kw as usize].push(id);
                } else {
                    complex_ids.push(id);
                }
            }
            i += 1;
        }

        if ids.is_empty() {
            return Err(CadError::Malformed(
                "no entity instances found in the STEP file".to_string(),
            ));
        }

        Ok(Self {
            bytes,
            ids,
            slot,
            starts,
            ends,
            code,
            names,
            code_of,
            members,
            complex_ids,
            complex_cache: HashMap::new(),
        })
    }

    #[allow(dead_code)]
    pub fn all_ids(&self) -> &[i64] {
        &self.ids
    }

    pub fn complex_ids(&self) -> &[i64] {
        &self.complex_ids
    }

    /// Ids of the simple instances with this keyword, in file order.
    pub fn ids_of(&self, type_name: &str) -> &[i64] {
        match self.code_of.get(type_name) {
            Some(&c) => &self.members[c as usize],
            None => &[],
        }
    }

    /// Keyword of a simple instance; empty for a complex or unknown one.
    pub fn type_of(&self, id: i64) -> &str {
        match self.slot.get(&id) {
            Some(&s) if self.code[s] >= 0 => &self.names[self.code[s] as usize],
            _ => "",
        }
    }

    #[allow(dead_code)]
    pub fn is_complex(&self, id: i64) -> bool {
        match self.slot.get(&id) {
            Some(&s) => self.code[s] < 0,
            None => false,
        }
    }

    /// All simple keywords present in the file.
    pub fn types(&self) -> &[String] {
        &self.names
    }

    pub fn record(&mut self, id: i64) -> Option<StepRecord> {
        let &s = self.slot.get(&id)?;
        let complex = self.code[s] < 0;
        if complex && let Some(c) = self.complex_cache.get(&id) {
            return Some(c.clone());
        }
        let start = self.starts[s];
        let end = self.ends[s];
        let p = self.bytes.as_slice();
        let mut i = start;
        let mut parts: Vec<(String, Vec<StepValue>)> = Vec::new();
        Self::skip_space(p, &mut i, end);
        if complex {
            i += 1;
            while i < end {
                Self::skip_space(p, &mut i, end);
                if i >= end || p[i] == b')' {
                    break;
                }
                let part = Self::parse_part(p, &mut i, end)?;
                parts.push(part);
            }
        } else {
            let part = Self::parse_part(p, &mut i, end)?;
            parts.push(part);
        }
        if parts.is_empty() {
            return None;
        }
        let rec = StepRecord { parts };
        if complex {
            self.complex_cache.insert(id, rec.clone());
        }
        Some(rec)
    }

    /// Text of the header section's `FILE_SCHEMA`, for diagnostics.
    #[allow(dead_code)]
    pub fn schema(&self) -> String {
        let needle = b"FILE_SCHEMA";
        let limit = self.bytes.len().min(8192);
        let mut i = 0usize;
        while i + needle.len() < limit {
            if self.bytes[i] == needle[0] && &self.bytes[i..i + needle.len()] == needle {
                let mut j = i + needle.len();
                let mut out: Vec<u8> = Vec::new();
                let mut inside = false;
                while j < limit && self.bytes[j] != b';' {
                    if self.bytes[j] == b'\'' {
                        inside = !inside;
                    } else if inside {
                        out.push(self.bytes[j]);
                    }
                    j += 1;
                }
                return String::from_utf8_lossy(&out).into_owned();
            }
            i += 1;
        }
        String::new()
    }

    #[inline]
    fn is_keyword(c: u8) -> bool {
        c.is_ascii_uppercase()
            || c.is_ascii_lowercase()
            || c.is_ascii_digit()
            || c == b'_'
            || c == b'-'
            || c == b'!'
    }

    fn skip_space(p: &[u8], i: &mut usize, n: usize) {
        while *i < n {
            let c = p[*i];
            if matches!(c, b' ' | b'\n' | b'\r' | b'\t' | 0x0C) {
                *i += 1;
            } else if c == b'/' && *i + 1 < n && p[*i + 1] == b'*' {
                *i += 2;
                while *i + 1 < n && !(p[*i] == b'*' && p[*i + 1] == b'/') {
                    *i += 1;
                }
                *i = n.min(*i + 2);
            } else {
                break;
            }
        }
    }

    fn parse_part(p: &[u8], i: &mut usize, n: usize) -> Option<(String, Vec<StepValue>)> {
        let s = *i;
        while *i < n && Self::is_keyword(p[*i]) {
            *i += 1;
        }
        if *i <= s {
            return None;
        }
        let name = String::from_utf8_lossy(&p[s..*i]).to_ascii_uppercase();
        Self::skip_space(p, i, n);
        if *i >= n || p[*i] != b'(' {
            return None;
        }
        *i += 1;
        Some((name, Self::parse_list(p, i, n, 0)))
    }

    /// Values up to the closing parenthesis; `i` starts just after the opening one.
    fn parse_list(p: &[u8], i: &mut usize, n: usize, depth: usize) -> Vec<StepValue> {
        let mut out: Vec<StepValue> = Vec::new();
        while *i < n {
            Self::skip_space(p, i, n);
            if *i >= n {
                break;
            }
            let c = p[*i];
            if c == b')' {
                *i += 1;
                break;
            }
            if c == b',' {
                *i += 1;
                continue;
            }
            out.push(Self::parse_value(p, i, n, depth));
        }
        out
    }

    fn parse_value(p: &[u8], i: &mut usize, n: usize, depth: usize) -> StepValue {
        let c = p[*i];
        match c {
            b'$' => {
                *i += 1;
                return StepValue::Null;
            }
            b'*' => {
                *i += 1;
                return StepValue::Derived;
            }
            b'#' => {
                *i += 1;
                let mut v: i64 = 0;
                while *i < n && p[*i].is_ascii_digit() {
                    v = v.wrapping_mul(10).wrapping_add((p[*i] - b'0') as i64);
                    *i += 1;
                }
                return StepValue::Ref(v);
            }
            b'\'' => {
                *i += 1;
                let mut out: Vec<u8> = Vec::new();
                while *i < n {
                    if p[*i] == b'\'' {
                        if *i + 1 < n && p[*i + 1] == b'\'' {
                            out.push(b'\'');
                            *i += 2;
                            continue;
                        }
                        *i += 1;
                        break;
                    }
                    out.push(p[*i]);
                    *i += 1;
                }
                return StepValue::Str(String::from_utf8_lossy(&out).into_owned());
            }
            b'"' => {
                // Binary literal `"..."`
                *i += 1;
                while *i < n && p[*i] != b'"' {
                    *i += 1;
                }
                if *i < n {
                    *i += 1;
                }
                return StepValue::Null;
            }
            b'(' => {
                *i += 1;
                if depth > 64 {
                    return StepValue::Null;
                }
                return StepValue::List(Self::parse_list(p, i, n, depth + 1));
            }
            b'.' if !(*i + 1 < n && p[*i + 1].is_ascii_digit()) => {
                *i += 1;
                let s = *i;
                while *i < n && p[*i] != b'.' && Self::is_keyword(p[*i]) {
                    *i += 1;
                }
                let name = String::from_utf8_lossy(&p[s..*i]).to_ascii_uppercase();
                if *i < n && p[*i] == b'.' {
                    *i += 1;
                }
                return StepValue::Enumeration(name);
            }
            _ => {}
        }

        if c.is_ascii_digit() || matches!(c, b'+' | b'-' | b'.') {
            return Self::parse_number(p, i, n);
        }
        if Self::is_keyword(c) {
            let s = *i;
            while *i < n && Self::is_keyword(p[*i]) {
                *i += 1;
            }
            let name = String::from_utf8_lossy(&p[s..*i]).to_ascii_uppercase();
            Self::skip_space(p, i, n);
            if *i < n && p[*i] == b'(' {
                *i += 1;
                if depth > 64 {
                    return StepValue::Null;
                }
                return StepValue::Typed(name, Self::parse_list(p, i, n, depth + 1));
            }
            return StepValue::Enumeration(name);
        }
        // Unknown character: step over it so the caller always makes progress.
        *i += 1;
        StepValue::Null
    }

    fn parse_number(p: &[u8], i: &mut usize, n: usize) -> StepValue {
        let s = *i;
        let mut negative = false;
        if p[*i] == b'+' || p[*i] == b'-' {
            negative = p[*i] == b'-';
            *i += 1;
        }
        let mut mantissa: u64 = 0;
        let mut exp10: i32 = 0;
        let mut lost = false;
        let mut real = false;
        while *i < n && p[*i].is_ascii_digit() {
            if mantissa < 100_000_000_000_000_000 {
                mantissa = mantissa * 10 + (p[*i] - b'0') as u64;
            } else {
                exp10 += 1;
                lost = true;
            }
            *i += 1;
        }
        if *i < n && p[*i] == b'.' {
            real = true;
            *i += 1;
            while *i < n && p[*i].is_ascii_digit() {
                if mantissa < 100_000_000_000_000_000 {
                    mantissa = mantissa * 10 + (p[*i] - b'0') as u64;
                    exp10 -= 1;
                } else {
                    lost = true;
                }
                *i += 1;
            }
        }
        if *i < n && matches!(p[*i], b'E' | b'e' | b'D' | b'd') {
            let mut j = *i + 1;
            let mut eneg = false;
            if j < n && (p[j] == b'+' || p[j] == b'-') {
                eneg = p[j] == b'-';
                j += 1;
            }
            if j < n && p[j].is_ascii_digit() {
                let mut e: i32 = 0;
                while j < n && p[j].is_ascii_digit() {
                    if e < 100_000 {
                        e = e * 10 + (p[j] - b'0') as i32;
                    }
                    j += 1;
                }
                exp10 += if eneg { -e } else { e };
                real = true;
                *i = j;
            }
        }
        if *i == s || (*i == s + 1 && matches!(p[s], b'+' | b'-' | b'.')) {
            *i = (*i).max(s + 1);
            return StepValue::Null;
        }
        if !real && !lost && mantissa <= (i64::MAX as u64) {
            return StepValue::Int(if negative {
                -(mantissa as i64)
            } else {
                mantissa as i64
            });
        }
        let v: f64 = if !lost && mantissa <= (1u64 << 53) && exp10.abs() <= 22 {
            // One correctly rounded operation on two exact doubles.
            let mut val = mantissa as f64;
            val = if exp10 < 0 {
                val / Self::POW10[(-exp10) as usize]
            } else {
                val * Self::POW10[exp10 as usize]
            };
            if negative { -val } else { val }
        } else {
            let buf: Vec<u8> = p[s..*i]
                .iter()
                .map(|&ch| if ch == b'D' || ch == b'd' { b'E' } else { ch })
                .collect();
            // Every byte in `p[s..*i]` is ASCII (`+`, `-`, `.`, `0-9`, `E`, `e`).
            let text = std::str::from_utf8(&buf).unwrap_or("");
            match text.parse::<f64>() {
                Ok(parsed) => parsed,
                Err(_) => return StepValue::Null,
            }
        };
        // `1E999` overflows to infinity: not a value any entity can use.
        if v.is_finite() {
            StepValue::Real(v)
        } else {
            StepValue::Null
        }
    }
}
