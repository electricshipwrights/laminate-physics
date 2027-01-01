//! Static `@grad -> *Primal*` call-graph safety guard across Laminate `.lam`/`.lay` sources
//! (replacing P2-8 in `scripts/check_sdf_foil_py.py`).
//!
//! Ensures no `@grad`-annotated function or kernel can transitively invoke any `*Primal*`
//! forward-only helper (which omits or zeroes adjoint/gradient paths).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::Path;

const KEYWORDS: &[&str] = &[
    "def", "kernel", "val", "var", "if", "else", "true", "false", "case", "class",
    "package", "import", "until", "for", "while", "return", "match", "select",
];

#[derive(Clone, Debug)]
pub struct TopLevelDef {
    pub pkg: String,
    pub name: String,
    pub is_grad: bool,
    pub is_kernel: bool,
    pub file: String,
    pub line: usize,
    pub wild_imports: Vec<String>,
    pub sym_imports: BTreeMap<String, String>,
    pub refs: BTreeSet<String>,
}

#[derive(Clone, Debug)]
pub struct GradPrimalViolation {
    pub grad_def: TopLevelDef,
    pub chain: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct GradPrimalAudit {
    pub files_scanned: usize,
    pub total_defs: usize,
    pub grad_defs: usize,
    pub primal_defs: usize,
    pub violations: Vec<GradPrimalViolation>,
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Replace `//` comments, `/* ... */` block comments, and `"..."` string literals with spaces
/// while preserving `\n` characters so line numbers remain exact.
pub fn strip_comments_and_strings(src: &str) -> String {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        let c = bytes[i];
        if c == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            while i < n && bytes[i] != b'\n' {
                out.push(' ');
                i += 1;
            }
        } else if c == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            out.push_str("  ");
            i += 2;
            while i < n && !(bytes[i] == b'*' && i + 1 < n && bytes[i + 1] == b'/') {
                out.push(if bytes[i] == b'\n' { '\n' } else { ' ' });
                i += 1;
            }
            if i + 1 < n {
                out.push_str("  ");
                i += 2;
            }
        } else if c == b'"' {
            out.push(' ');
            i += 1;
            while i < n && bytes[i] != b'"' {
                if bytes[i] == b'\\' && i + 1 < n {
                    out.push_str("  ");
                    i += 2;
                } else {
                    out.push(if bytes[i] == b'\n' { '\n' } else { ' ' });
                    i += 1;
                }
            }
            if i < n {
                out.push(' ');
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

fn skip_balanced(b: &[u8], mut pos: usize, open_ch: u8, close_ch: u8) -> usize {
    let mut depth = 0usize;
    while pos < b.len() {
        let ch = b[pos];
        if ch == open_ch {
            depth += 1;
        } else if ch == close_ch {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return pos + 1;
            }
        }
        pos += 1;
    }
    b.len()
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

fn match_word_at(b: &[u8], i: usize, word: &[u8]) -> Option<usize> {
    let end = i + word.len();
    if end <= b.len() && &b[i..end] == word && (end == b.len() || !is_ident_cont(b[end])) {
        Some(end)
    } else {
        None
    }
}

fn read_ident(b: &[u8], i: usize) -> Option<(&str, usize)> {
    if i >= b.len() || !is_ident_start(b[i]) {
        return None;
    }
    let mut j = i + 1;
    while j < b.len() && is_ident_cont(b[j]) {
        j += 1;
    }
    std::str::from_utf8(&b[i..j]).ok().map(|s| (s, j))
}

fn starts_top_decl(b: &[u8], mut i: usize) -> bool {
    while i < b.len() && matches!(b[i], b' ' | b'\t') {
        i += 1;
    }
    if i >= b.len() {
        return false;
    }
    if b[i] == b'@' && match_word_at(b, i + 1, b"grad").is_some() {
        return true;
    }
    if let Some(after_k) = match_word_at(b, i, b"kernel") {
        let mut j = after_k;
        while j < b.len() && matches!(b[j], b' ' | b'\t') {
            j += 1;
        }
        if match_word_at(b, j, b"def").is_some() {
            return true;
        }
    }
    if let Some(after_c) = match_word_at(b, i, b"case") {
        let mut j = after_c;
        while j < b.len() && matches!(b[j], b' ' | b'\t') {
            j += 1;
        }
        if match_word_at(b, j, b"class").is_some() {
            return true;
        }
    }
    match_word_at(b, i, b"def").is_some()
        || match_word_at(b, i, b"val").is_some()
        || match_word_at(b, i, b"grad").is_some()
        || match_word_at(b, i, b"package").is_some()
        || match_word_at(b, i, b"import").is_some()
}

/// Extract identifier references from a cleaned source slice, skipping keywords, parameter names,
/// and field/method accesses preceded by `.` or another identifier character.
fn extract_refs(body: &[u8], param_names: &BTreeSet<String>) -> BTreeSet<String> {
    let mut refs = BTreeSet::new();
    let mut p = 0usize;
    while p < body.len() {
        if is_ident_start(body[p]) {
            let preceded = p > 0 && (body[p - 1] == b'.' || is_ident_cont(body[p - 1]));
            let mut q = p + 1;
            while q < body.len() && is_ident_cont(body[q]) {
                q += 1;
            }
            if !preceded
                && let Ok(sym) = std::str::from_utf8(&body[p..q])
                && !KEYWORDS.contains(&sym)
                && !param_names.contains(sym)
            {
                refs.insert(sym.to_string());
            }
            p = q;
        } else {
            p += 1;
        }
    }
    refs
}

/// Parse `def bwd(...) = ...` inside a `grad <name> { ... }` block body so backward passes
/// are audited for accidental `*Primal*` calls too.
fn parse_grad_block_bwd_defs(
    clean: &str,
    block_start: usize,
    block_end: usize,
    owner_name: &str,
    pkg: &str,
    path: &str,
    wild_imports: &[String],
    sym_imports: &BTreeMap<String, String>,
) -> Vec<TopLevelDef> {
    let b = clean.as_bytes();
    let mut i = block_start;
    let mut out = Vec::new();
    while i < block_end {
        let ch = b[i];
        if matches!(ch, b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
            continue;
        }
        if let Some(after_case) = match_word_at(b, i, b"case") {
            let j = skip_ws(b, after_case);
            if match_word_at(b, j, b"class").is_some() {
                i = j + 5;
                while i < block_end && !matches!(b[i], b'{' | b'(' | b'[' | b'\n') {
                    i += 1;
                }
                if i < block_end && b[i] == b'[' {
                    i = skip_balanced(b, i, b'[', b']').min(block_end);
                }
                i = skip_ws(b, i);
                if i < block_end && b[i] == b'(' {
                    i = skip_balanced(b, i, b'(', b')').min(block_end);
                }
                i = skip_ws(b, i);
                if i < block_end && b[i] == b'{' {
                    i = skip_balanced(b, i, b'{', b'}').min(block_end);
                }
                continue;
            }
        }
        if let Some(after_def) = match_word_at(b, i, b"def") {
            let name_pos = skip_ws(b, after_def);
            if let Some((mname, mut j)) = read_ident(b, name_pos) {
                let line_no = b[..i].iter().filter(|&&c| c == b'\n').count() + 1;
                j = skip_ws(b, j);
                if j < block_end && b[j] == b'[' {
                    j = skip_balanced(b, j, b'[', b']').min(block_end);
                }
                let mut param_names = BTreeSet::new();
                j = skip_ws(b, j);
                if j < block_end && b[j] == b'(' {
                    let end_p = skip_balanced(b, j, b'(', b')').min(block_end);
                    let p_txt = &clean[j + 1..end_p.saturating_sub(1)];
                    for part in p_txt.split(',') {
                        let pb = part.trim_start().as_bytes();
                        if let Some((pname, _)) = read_ident(pb, 0) {
                            param_names.insert(pname.to_string());
                        }
                    }
                    j = end_p;
                }
                let mut depth = 0usize;
                while j < block_end {
                    let cj = b[j];
                    if matches!(cj, b'(' | b'[') {
                        depth += 1;
                    } else if matches!(cj, b')' | b']') {
                        depth = depth.saturating_sub(1);
                    } else if cj == b'='
                        && depth == 0
                        && (j + 1 >= block_end || !matches!(b[j + 1], b'=' | b'>'))
                    {
                        j += 1;
                        break;
                    }
                    j += 1;
                }
                j = skip_ws(b, j);
                let body_start = j;
                let body_end = if j < block_end && b[j] == b'{' {
                    skip_balanced(b, j, b'{', b'}').min(block_end)
                } else {
                    let mut depth = 0usize;
                    let mut k = j;
                    let mut end = block_end;
                    while k < block_end {
                        let ck = b[k];
                        if matches!(ck, b'(' | b'[' | b'{') {
                            depth += 1;
                        } else if matches!(ck, b')' | b']' | b'}') {
                            depth = depth.saturating_sub(1);
                        } else if ck == b'\n' && depth == 0 && starts_top_decl(b, k + 1) {
                            end = k;
                            break;
                        }
                        k += 1;
                    }
                    end
                };
                if mname == "bwd" {
                    out.push(TopLevelDef {
                        pkg: pkg.to_string(),
                        name: format!("{owner_name}::bwd"),
                        is_grad: true,
                        is_kernel: false,
                        file: path.to_string(),
                        line: line_no,
                        wild_imports: wild_imports.to_vec(),
                        sym_imports: sym_imports.clone(),
                        refs: extract_refs(&b[body_start..body_end], &param_names),
                    });
                }
                i = body_end;
                continue;
            }
        }
        if ch == b'{' {
            i = skip_balanced(b, i, b'{', b'}').min(block_end);
            continue;
        }
        match b[i..block_end].iter().position(|&c| c == b'\n') {
            Some(off) => i += off + 1,
            None => break,
        }
    }
    out
}

fn parse_lam_file(
    path: &str,
    raw_src: &str,
) -> (Vec<TopLevelDef>, Vec<TopLevelDef>, BTreeSet<(String, String)>) {
    let clean = strip_comments_and_strings(raw_src);
    let b = clean.as_bytes();
    let n = b.len();

    let mut pkg = format!("<file:{path}>");
    let mut wild_imports = Vec::new();
    let mut sym_imports = BTreeMap::new();
    let mut custom_grad_blocks: BTreeSet<(String, String)> = BTreeSet::new();
    let mut bwd_defs: Vec<TopLevelDef> = Vec::new();

    for line in clean.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("package")
            && rest.starts_with(|c: char| c.is_ascii_whitespace())
        {
            let tok: String = rest
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '.')
                .collect();
            if !tok.is_empty() && pkg.starts_with("<file:") {
                pkg = tok;
            }
        } else if let Some(rest) = trimmed.strip_prefix("import")
            && rest.starts_with(|c: char| c.is_ascii_whitespace())
        {
            let tok: String = rest
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '.' || *c == '*')
                .collect();
            if let Some((imp_pkg, imp_sym)) = tok.rsplit_once('.') {
                if imp_sym == "*" {
                    wild_imports.push(imp_pkg.to_string());
                } else if !imp_sym.is_empty() {
                    sym_imports.insert(imp_sym.to_string(), imp_pkg.to_string());
                }
            }
        }
    }

    let mut defs = Vec::new();
    let mut i = 0usize;
    let mut pending_grad = false;

    while i < n {
        let ch = b[i];
        if matches!(ch, b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
            continue;
        }
        // Parse `grad <name>[...] { ... }` custom VJP override blocks: record `(pkg, name)` ONLY
        // when a `{ ... }` block actually follows, and extract `def bwd` for `*Primal*` auditing
        // while allowing `def fwd` to invoke `*Primal*` forward solvers.
        if let Some(after_grad) = match_word_at(b, i, b"grad") {
            pending_grad = false;
            let name_pos = skip_ws(b, after_grad);
            if let Some((gname, mut j)) = read_ident(b, name_pos) {
                j = skip_ws(b, j);
                if j < n && b[j] == b'[' {
                    j = skip_balanced(b, j, b'[', b']');
                }
                j = skip_ws(b, j);
                if j < n && b[j] == b'{' {
                    custom_grad_blocks.insert((pkg.clone(), gname.to_string()));
                    let block_end = skip_balanced(b, j, b'{', b'}');
                    bwd_defs.extend(parse_grad_block_bwd_defs(
                        &clean,
                        j + 1,
                        block_end.saturating_sub(1),
                        gname,
                        &pkg,
                        path,
                        &wild_imports,
                        &sym_imports,
                    ));
                    i = block_end;
                    continue;
                }
            }
        }
        // Skip `case class ... (...) { ... }` declarations
        if let Some(after_case) = match_word_at(b, i, b"case") {
            let j = skip_ws(b, after_case);
            if match_word_at(b, j, b"class").is_some() {
                pending_grad = false;
                i = j + 5;
                while i < n && !matches!(b[i], b'{' | b'(' | b'[' | b'\n') {
                    i += 1;
                }
                if i < n && b[i] == b'[' {
                    i = skip_balanced(b, i, b'[', b']');
                }
                i = skip_ws(b, i);
                if i < n && b[i] == b'(' {
                    i = skip_balanced(b, i, b'(', b')');
                }
                i = skip_ws(b, i);
                if i < n && b[i] == b'{' {
                    i = skip_balanced(b, i, b'{', b'}');
                }
                continue;
            }
        }
        // Annotation `@name`
        if ch == b'@'
            && let Some((ann, end_ann)) = read_ident(b, i + 1)
        {
            if ann == "grad" {
                pending_grad = true;
            }
            i = end_ann;
            continue;
        }
        // `(kernel)? def <name>`
        let def_match = if let Some(after_k) = match_word_at(b, i, b"kernel") {
            let j = skip_ws(b, after_k);
            match_word_at(b, j, b"def").map(|after_d| (true, after_d))
        } else {
            match_word_at(b, i, b"def").map(|after_d| (false, after_d))
        };
        if let Some((is_kernel, after_def)) = def_match {
            let name_pos = skip_ws(b, after_def);
            if let Some((name_str, mut j)) = read_ident(b, name_pos) {
                let name = name_str.to_string();
                let is_grad = pending_grad;
                pending_grad = false;
                let line_no = b[..i].iter().filter(|&&c| c == b'\n').count() + 1;

                j = skip_ws(b, j);
                if j < n && b[j] == b'[' {
                    j = skip_balanced(b, j, b'[', b']');
                }
                let mut param_names = BTreeSet::new();
                j = skip_ws(b, j);
                if j < n && b[j] == b'(' {
                    let end_p = skip_balanced(b, j, b'(', b')');
                    let p_txt = &clean[j + 1..end_p.saturating_sub(1)];
                    for part in p_txt.split(',') {
                        let pb = part.trim_start().as_bytes();
                        if let Some((pname, _)) = read_ident(pb, 0) {
                            param_names.insert(pname.to_string());
                        }
                    }
                    j = end_p;
                }
                // Scan to '=' at paren/bracket depth 0 (skipping return type annotation)
                let mut depth = 0usize;
                while j < n {
                    let cj = b[j];
                    if matches!(cj, b'(' | b'[') {
                        depth += 1;
                    } else if matches!(cj, b')' | b']') {
                        depth = depth.saturating_sub(1);
                    } else if cj == b'='
                        && depth == 0
                        && (j + 1 >= n || !matches!(b[j + 1], b'=' | b'>'))
                    {
                        j += 1;
                        break;
                    }
                    j += 1;
                }
                j = skip_ws(b, j);
                let body_start = j;
                let body_end = if j < n && b[j] == b'{' {
                    skip_balanced(b, j, b'{', b'}')
                } else {
                    let mut depth = 0usize;
                    let mut k = j;
                    let mut end = n;
                    while k < n {
                        let ck = b[k];
                        if matches!(ck, b'(' | b'[' | b'{') {
                            depth += 1;
                        } else if matches!(ck, b')' | b']' | b'}') {
                            depth = depth.saturating_sub(1);
                        } else if ck == b'\n' && depth == 0 && starts_top_decl(b, k + 1) {
                            end = k;
                            break;
                        }
                        k += 1;
                    }
                    end
                };

                let refs = extract_refs(&b[body_start..body_end], &param_names);

                defs.push(TopLevelDef {
                    pkg: pkg.clone(),
                    name,
                    is_grad,
                    is_kernel,
                    file: path.to_string(),
                    line: line_no,
                    wild_imports: wild_imports.clone(),
                    sym_imports: sym_imports.clone(),
                    refs,
                });
                i = body_end;
                continue;
            }
        }
        if ch == b'{' {
            pending_grad = false;
            i = skip_balanced(b, i, b'{', b'}');
            continue;
        }
        if match_word_at(b, i, b"package").is_some()
            || match_word_at(b, i, b"import").is_some()
            || match_word_at(b, i, b"val").is_some()
        {
            pending_grad = false;
        }
        match b[i..].iter().position(|&c| c == b'\n') {
            Some(off) => i += off + 1,
            None => break,
        }
    }
    (defs, bwd_defs, custom_grad_blocks)
}

/// Audit a map of `relative_path -> source_text` for `@grad -> *Primal*` reachability violations.
pub fn find_grad_primal_violations(sources: &BTreeMap<String, String>) -> GradPrimalAudit {
    let mut all_defs = Vec::new();
    let mut bwd_roots = Vec::new();
    let mut by_pkg: BTreeMap<String, BTreeMap<String, Vec<usize>>> = BTreeMap::new();
    let mut custom_grads: BTreeSet<(String, String)> = BTreeSet::new();
    for (path, src) in sources {
        let (defs, bwds, cg) = parse_lam_file(path, src);
        custom_grads.extend(cg);
        bwd_roots.extend(bwds);
        for d in defs {
            let idx = all_defs.len();
            by_pkg
                .entry(d.pkg.clone())
                .or_default()
                .entry(d.name.clone())
                .or_default()
                .push(idx);
            all_defs.push(d);
        }
    }

    let resolve_callees = |d: &TopLevelDef| -> Vec<usize> {
        let mut out = Vec::new();
        for sym in &d.refs {
            if let Some(idxs) = by_pkg.get(&d.pkg).and_then(|m| m.get(sym)) {
                out.extend(idxs.iter().copied());
            } else if let Some(t_pkg) = d.sym_imports.get(sym) {
                if let Some(idxs) = by_pkg.get(t_pkg).and_then(|m| m.get(sym)) {
                    out.extend(idxs.iter().copied());
                }
            } else {
                for imp_pkg in &d.wild_imports {
                    if let Some(idxs) = by_pkg.get(imp_pkg).and_then(|m| m.get(sym)) {
                        out.extend(idxs.iter().copied());
                        break;
                    }
                }
            }
        }
        out
    };

    let mut violations = Vec::new();
    let mut grad_count = 0usize;
    let mut primal_count = 0usize;

    let audit_root = |root_def: &TopLevelDef,
                      start_idx: Option<usize>,
                      violations: &mut Vec<GradPrimalViolation>| {
        let mut visited = BTreeSet::new();
        if let Some(si) = start_idx {
            visited.insert(si);
        }
        let mut q: VecDeque<(Vec<usize>, Vec<String>)> = VecDeque::new();
        q.push_back((
            resolve_callees(root_def),
            vec![format!("{}.{}", root_def.pkg, root_def.name)],
        ));
        while let Some((callees, chain)) = q.pop_front() {
            for callee_idx in callees {
                let callee = &all_defs[callee_idx];
                let mut new_chain = chain.clone();
                new_chain.push(format!("{}.{}", callee.pkg, callee.name));
                if callee.name.to_ascii_lowercase().contains("primal") {
                    violations.push(GradPrimalViolation {
                        grad_def: root_def.clone(),
                        chain: new_chain,
                    });
                    continue;
                }
                // Stop descending into a callee's primal body if it has an explicit custom `grad`
                // block (its `bwd` is audited independently via `bwd_roots`).
                if custom_grads.contains(&(callee.pkg.clone(), callee.name.clone())) {
                    continue;
                }
                if visited.insert(callee_idx) {
                    q.push_back((resolve_callees(callee), new_chain));
                }
            }
        }
    };

    for (root_idx, root_def) in all_defs.iter().enumerate() {
        if root_def.name.to_ascii_lowercase().contains("primal") {
            primal_count += 1;
        }
        if !root_def.is_grad {
            continue;
        }
        grad_count += 1;
        if custom_grads.contains(&(root_def.pkg.clone(), root_def.name.clone())) {
            continue;
        }
        audit_root(root_def, Some(root_idx), &mut violations);
    }

    // Also audit every custom `grad <name> { def bwd(...) ... }` backward pass for `*Primal*` calls
    for bwd_def in &bwd_roots {
        audit_root(bwd_def, None, &mut violations);
    }

    GradPrimalAudit {
        files_scanned: sources.len(),
        total_defs: all_defs.len(),
        grad_defs: grad_count,
        primal_defs: primal_count,
        violations,
    }
}

/// Scan all `.lam` and `.lay` files under `stdlib/` and `lam_*/` in `repo_root`.
pub fn check_repo_grad_primal_safety(repo_root: &Path) -> Result<GradPrimalAudit, String> {
    let mut sources = BTreeMap::new();
    let mut dirs = Vec::new();
    let stdlib_dir = repo_root.join("stdlib");
    if stdlib_dir.is_dir() {
        dirs.push(stdlib_dir);
    }
    let rd = fs::read_dir(repo_root)
        .map_err(|e| format!("read_dir {}: {e}", repo_root.display()))?;
    for entry in rd {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with("lam_") && entry.path().is_dir() {
            dirs.push(entry.path());
        }
    }
    dirs.sort();
    for dir in dirs {
        let entries = fs::read_dir(&dir)
            .map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| e.to_string())?;
            let path = entry.path();
            let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
            if ext == "lam" || ext == "lay" {
                let rel = path
                    .strip_prefix(repo_root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .replace('\\', "/");
                let text = fs::read_to_string(&path)
                    .map_err(|e| format!("read {}: {e}", path.display()))?;
                sources.insert(rel, text);
            }
        }
    }
    Ok(find_grad_primal_violations(&sources))
}
