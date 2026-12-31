//! Lightweight parsers for Laminate `.lam`/`.lay` sources and Starlark/Python call syntax
//! (`BUILD.bazel` `lam_corpus`/`lam_library`/`lam_py_test` and `scorecard_suites.py` `Suite`).

use std::collections::{BTreeMap, BTreeSet};

/// Strips `/* ... */` block comments and `// ...` line comments from Laminate source code.
pub fn strip_lam_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0;
    while i < n {
        if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < n && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(n);
        } else if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
        } else {
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Extracts `import pkg.mod.*` pairs from comment-stripped Laminate source.
pub fn extract_lam_imports(clean: &str) -> BTreeSet<(String, String)> {
    let mut out = BTreeSet::new();
    for line in clean.lines() {
        let trimmed = line.trim_start();
        let Some(rest) = trimmed.strip_prefix("import") else {
            continue;
        };
        if !rest.starts_with(|c: char| c.is_ascii_whitespace()) {
            continue;
        }
        let rest = rest.trim_start();
        let b = rest.as_bytes();
        let mut i = 0;
        if i >= b.len() || !is_ident_start(b[i]) {
            continue;
        }
        while i < b.len() && is_ident_cont(b[i]) {
            i += 1;
        }
        let pkg = &rest[..i];
        if i >= b.len() || b[i] != b'.' {
            continue;
        }
        i += 1;
        let mod_start = i;
        if i >= b.len() || !is_ident_start(b[i]) {
            continue;
        }
        while i < b.len() && is_ident_cont(b[i]) {
            i += 1;
        }
        let module = &rest[mod_start..i];
        out.insert((pkg.to_string(), module.to_string()));
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum LamTok {
    Ident(String),
    At,
    LParen,
    RParen,
    Other,
}

fn tokenize_lam(clean: &str) -> Vec<LamTok> {
    let b = clean.as_bytes();
    let n = b.len();
    let mut toks = Vec::new();
    let mut i = 0;
    while i < n {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
        } else if is_ident_start(c) {
            let start = i;
            i += 1;
            while i < n && is_ident_cont(b[i]) {
                i += 1;
            }
            toks.push(LamTok::Ident(clean[start..i].to_string()));
        } else if c == b'@' {
            toks.push(LamTok::At);
            i += 1;
        } else if c == b'(' {
            toks.push(LamTok::LParen);
            i += 1;
        } else if c == b')' {
            toks.push(LamTok::RParen);
            i += 1;
        } else if c == b'"' {
            i += 1;
            while i < n {
                if b[i] == b'\\' && i + 1 < n {
                    i += 2;
                } else if b[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            toks.push(LamTok::Other);
        } else {
            toks.push(LamTok::Other);
            i += 1;
        }
    }
    toks
}

/// Extracts all `kernel def <name>` names from comment-stripped Laminate source.
pub fn extract_kernel_defs(clean: &str) -> Vec<String> {
    let toks = tokenize_lam(clean);
    let mut out = Vec::new();
    for w in toks.windows(3) {
        if let [LamTok::Ident(k), LamTok::Ident(d), LamTok::Ident(name)] = w
            && k == "kernel"
            && d == "def"
        {
            out.push(name.clone());
        }
    }
    out
}

/// Extracts all `@grad ... kernel def <name>` names from comment-stripped Laminate source,
/// matching `@grad(?:\([^)]*\))?(?:\s+@\w+(?:\([^)]*\))?)*\s+kernel\s+def\s+(\w+)`.
pub fn extract_grad_kernel_defs(clean: &str) -> Vec<String> {
    let toks = tokenize_lam(clean);
    let n = toks.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        if toks[i] == LamTok::At
            && i + 1 < n
            && matches!(&toks[i + 1], LamTok::Ident(s) if s == "grad")
        {
            let mut j = i + 2;
            // Optional (...) after @grad
            if j < n && toks[j] == LamTok::LParen {
                let mut depth = 1usize;
                j += 1;
                while j < n && depth > 0 {
                    match toks[j] {
                        LamTok::LParen => depth += 1,
                        LamTok::RParen => depth -= 1,
                        _ => {}
                    }
                    j += 1;
                }
            }
            // Zero or more subsequent @attr(...) annotations
            while j + 1 < n && toks[j] == LamTok::At && matches!(toks[j + 1], LamTok::Ident(_)) {
                j += 2;
                if j < n && toks[j] == LamTok::LParen {
                    let mut depth = 1usize;
                    j += 1;
                    while j < n && depth > 0 {
                        match toks[j] {
                            LamTok::LParen => depth += 1,
                            LamTok::RParen => depth -= 1,
                            _ => {}
                        }
                        j += 1;
                    }
                }
            }
            if j + 2 < n
                && matches!(&toks[j], LamTok::Ident(s) if s == "kernel")
                && matches!(&toks[j + 1], LamTok::Ident(s) if s == "def")
                && let LamTok::Ident(name) = &toks[j + 2]
            {
                out.push(name.clone());
                i = j + 3;
                continue;
            }
        }
        i += 1;
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StarVal {
    Str(String),
    Bool(bool),
    Ident(String),
    List(Vec<StarVal>),
    Other,
}

impl StarVal {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            StarVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            StarVal::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_ident(&self) -> Option<&str> {
        match self {
            StarVal::Ident(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_str_list(&self) -> Vec<String> {
        match self {
            StarVal::List(items) => items
                .iter()
                .filter_map(|v| v.as_str().map(ToString::to_string))
                .collect(),
            _ => Vec::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct StarCall {
    pub func: String,
    pub positional: Vec<StarVal>,
    pub kwargs: BTreeMap<String, StarVal>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum PyTok {
    Ident(String),
    Str(String),
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Comma,
    Eq,
    Dot,
    Other,
}

fn is_py_str_prefix_char(c: u8) -> bool {
    matches!(c, b'r' | b'R' | b'b' | b'B' | b'f' | b'F' | b'u' | b'U')
}

fn py_string_prefix_len(b: &[u8], i: usize) -> Option<(usize, bool)> {
    let n = b.len();
    if i < n && (b[i] == b'"' || b[i] == b'\'') {
        return Some((0, false));
    }
    if i + 1 < n && is_py_str_prefix_char(b[i]) && (b[i + 1] == b'"' || b[i + 1] == b'\'') {
        return Some((1, b[i] == b'r' || b[i] == b'R'));
    }
    if i + 2 < n
        && is_py_str_prefix_char(b[i])
        && is_py_str_prefix_char(b[i + 1])
        && (b[i + 2] == b'"' || b[i + 2] == b'\'')
    {
        let raw = matches!(b[i], b'r' | b'R') || matches!(b[i + 1], b'r' | b'R');
        return Some((2, raw));
    }
    None
}

fn tokenize_starlark(src: &str) -> Vec<PyTok> {
    let b = src.as_bytes();
    let n = b.len();
    let mut toks = Vec::new();
    let mut i = 0;
    while i < n {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
        } else if c == b'#' {
            while i < n && b[i] != b'\n' {
                i += 1;
            }
        } else if let Some((plen, raw)) = py_string_prefix_len(b, i) {
            let (s, next) = read_py_string(src, i + plen, raw);
            toks.push(PyTok::Str(s));
            i = next;
        } else if is_ident_start(c) {
            let start = i;
            i += 1;
            while i < n && is_ident_cont(b[i]) {
                i += 1;
            }
            toks.push(PyTok::Ident(src[start..i].to_string()));
        } else {
            match c {
                b'(' => toks.push(PyTok::LParen),
                b')' => toks.push(PyTok::RParen),
                b'[' => toks.push(PyTok::LBracket),
                b']' => toks.push(PyTok::RBracket),
                b'{' => toks.push(PyTok::LBrace),
                b'}' => toks.push(PyTok::RBrace),
                b',' => toks.push(PyTok::Comma),
                b'.' => toks.push(PyTok::Dot),
                b'=' => {
                    if i + 1 < n && b[i + 1] == b'=' {
                        toks.push(PyTok::Other);
                        i += 1;
                    } else {
                        toks.push(PyTok::Eq);
                    }
                }
                _ => toks.push(PyTok::Other),
            }
            i += 1;
        }
    }
    toks
}

fn read_py_string(src: &str, start: usize, raw: bool) -> (String, usize) {
    let b = src.as_bytes();
    let n = b.len();
    let quote = b[start];
    let triple = start + 2 < n && b[start + 1] == quote && b[start + 2] == quote;
    let mut i = if triple { start + 3 } else { start + 1 };
    let mut out = String::new();
    while i < n {
        if b[i] == b'\\' && i + 1 < n {
            let next_ch = src[i + 1..].chars().next().unwrap();
            if raw {
                out.push('\\');
                out.push(next_ch);
            } else {
                match next_ch {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    'r' => out.push('\r'),
                    '\\' => out.push('\\'),
                    '\'' => out.push('\''),
                    '"' => out.push('"'),
                    other => {
                        out.push('\\');
                        out.push(other);
                    }
                }
            }
            i += 1 + next_ch.len_utf8();
            continue;
        }
        if triple {
            if i + 2 < n && b[i] == quote && b[i + 1] == quote && b[i + 2] == quote {
                return (out, i + 3);
            }
        } else if b[i] == quote {
            return (out, i + 1);
        }
        let ch = src[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    (out, n)
}

fn parse_star_expr(toks: &[PyTok], pos: &mut usize) -> StarVal {
    if *pos >= toks.len() {
        return StarVal::Other;
    }
    let val = match &toks[*pos] {
        PyTok::Str(s) => {
            // Handle implicit adjacent string literal concatenation ("foo" "bar")
            let mut combined = s.clone();
            *pos += 1;
            while *pos < toks.len() {
                if let PyTok::Str(next) = &toks[*pos] {
                    combined.push_str(next);
                    *pos += 1;
                } else {
                    break;
                }
            }
            StarVal::Str(combined)
        }
        PyTok::Ident(id) if id == "True" => {
            *pos += 1;
            StarVal::Bool(true)
        }
        PyTok::Ident(id) if id == "False" => {
            *pos += 1;
            StarVal::Bool(false)
        }
        PyTok::Ident(id) => {
            let s = id.clone();
            *pos += 1;
            // If followed by `(` or `.` etc., skip complex expression tokens until `,` / `)` / `]`
            if *pos < toks.len()
                && !matches!(
                    toks[*pos],
                    PyTok::Comma | PyTok::RParen | PyTok::RBracket | PyTok::RBrace
                )
            {
                skip_balanced_to_delim(toks, pos);
                return StarVal::Other;
            }
            StarVal::Ident(s)
        }
        PyTok::LBracket | PyTok::LParen => {
            let close = if toks[*pos] == PyTok::LBracket {
                PyTok::RBracket
            } else {
                PyTok::RParen
            };
            *pos += 1;
            let mut items = Vec::new();
            while *pos < toks.len() && toks[*pos] != close {
                let item = parse_star_expr(toks, pos);
                items.push(item);
                if *pos < toks.len() && toks[*pos] == PyTok::Comma {
                    *pos += 1;
                } else if *pos < toks.len() && toks[*pos] != close {
                    skip_balanced_to_delim(toks, pos);
                    if *pos < toks.len() && toks[*pos] == PyTok::Comma {
                        *pos += 1;
                    }
                }
            }
            if *pos < toks.len() && toks[*pos] == close {
                *pos += 1;
            }
            StarVal::List(items)
        }
        _ => {
            skip_balanced_to_delim(toks, pos);
            return StarVal::Other;
        }
    };
    // If binary op (`+`, etc.) follows a simple value, skip the remainder of this argument expression.
    if *pos < toks.len()
        && !matches!(
            toks[*pos],
            PyTok::Comma | PyTok::RParen | PyTok::RBracket | PyTok::RBrace
        )
    {
        skip_balanced_to_delim(toks, pos);
        return StarVal::Other;
    }
    val
}

fn skip_balanced_to_delim(toks: &[PyTok], pos: &mut usize) {
    let mut depth = 0usize;
    while *pos < toks.len() {
        match toks[*pos] {
            PyTok::LParen | PyTok::LBracket | PyTok::LBrace => {
                depth += 1;
                *pos += 1;
            }
            PyTok::RParen | PyTok::RBracket | PyTok::RBrace => {
                if depth == 0 {
                    return;
                }
                depth -= 1;
                *pos += 1;
            }
            PyTok::Comma if depth == 0 => return,
            _ => *pos += 1,
        }
    }
}

/// Parses calls matching any name in `func_names` from Starlark (`BUILD.bazel`) or Python source.
///
/// When `top_level_only` is true, only calls at nesting depth 0 (matching Python `ast.parse`
/// `tree.body` `Expr(Call)` scans) are returned; when false, calls inside top-level containers
/// (such as `SUITES = [Suite(...), ...]`) are also returned.
pub fn parse_calls(src: &str, func_names: &[&str], top_level_only: bool) -> Vec<StarCall> {
    let toks = tokenize_starlark(src);
    let n = toks.len();
    let mut calls = Vec::new();
    let mut depth = 0usize;
    let mut i = 0;
    while i < n {
        let is_attr_or_def = i > 0
            && (matches!(&toks[i - 1], PyTok::Dot)
                || matches!(&toks[i - 1], PyTok::Ident(kw) if kw == "def" || kw == "class"));
        match &toks[i] {
            PyTok::Ident(name)
                if !is_attr_or_def
                    && (!top_level_only || depth == 0)
                    && i + 1 < n
                    && toks[i + 1] == PyTok::LParen
                    && func_names.contains(&name.as_str()) =>
            {
                let func = name.clone();
                let mut pos = i + 2;
                let mut positional = Vec::new();
                let mut kwargs = BTreeMap::new();
                while pos < n && toks[pos] != PyTok::RParen {
                    if pos + 1 < n
                        && let PyTok::Ident(k) = &toks[pos]
                        && toks[pos + 1] == PyTok::Eq
                    {
                        let key = k.clone();
                        pos += 2;
                        let val = parse_star_expr(&toks, &mut pos);
                        kwargs.insert(key, val);
                    } else {
                        let val = parse_star_expr(&toks, &mut pos);
                        positional.push(val);
                    }
                    if pos < n && toks[pos] == PyTok::Comma {
                        pos += 1;
                    } else if pos < n && toks[pos] != PyTok::RParen {
                        skip_balanced_to_delim(&toks, &mut pos);
                        if pos < n && toks[pos] == PyTok::Comma {
                            pos += 1;
                        }
                    }
                }
                if pos < n && toks[pos] == PyTok::RParen {
                    pos += 1;
                }
                calls.push(StarCall {
                    func,
                    positional,
                    kwargs,
                });
                i = pos;
            }
            PyTok::LParen | PyTok::LBracket | PyTok::LBrace => {
                depth += 1;
                i += 1;
            }
            PyTok::RParen | PyTok::RBracket | PyTok::RBrace => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            _ => i += 1,
        }
    }
    calls
}
