//! Frontmatter parser, wikilink index, and clean Markdown -> HTML renderer.

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Frontmatter {
    pub title: String,
    pub slug: Option<String>,
    pub category: String,
    pub summary: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub nav_order: usize,
    #[serde(default)]
    pub wide: bool,
    pub infobox: Option<Infobox>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Infobox {
    pub title: Option<String>,
    pub subtitle: Option<String>,
    pub image: Option<String>,
    pub caption: Option<String>,
    #[serde(default)]
    pub rows: Vec<InfoboxRow>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct InfoboxRow {
    pub label: String,
    pub value: String,
}

#[derive(Debug, Clone)]
pub struct Article {
    pub slug: String,
    pub title: String,
    pub category: String,
    pub summary: String,
    pub aliases: Vec<String>,
    pub nav_order: usize,
    pub wide: bool,
    pub infobox: Option<Infobox>,
    pub body: String,
}

#[derive(Debug, Clone)]
pub struct TocEntry {
    pub level: u8,
    pub id: String,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct Footnote {
    pub number: usize,
    pub key: String,
    pub html: String,
}

#[derive(Debug, Clone)]
pub struct RenderedBody {
    pub html: String,
    pub toc: Vec<TocEntry>,
    pub footnotes: Vec<Footnote>,
    pub out_links: BTreeSet<String>,
    pub broken_links: Vec<String>,
}

/// Maps normalized slugs, titles, and aliases to canonical article slugs.
#[derive(Debug, Clone)]
pub struct LinkIndex {
    lookup: BTreeMap<String, String>,
    titles: BTreeMap<String, String>,
}

impl LinkIndex {
    pub fn build(articles: &[Article]) -> Result<Self, String> {
        let mut lookup = BTreeMap::new();
        let mut titles = BTreeMap::new();

        for art in articles {
            if titles.contains_key(&art.slug) {
                return Err(format!("duplicate article slug `{}`", art.slug));
            }
            titles.insert(art.slug.clone(), art.title.clone());
            lookup.insert(norm_key(&art.slug), art.slug.clone());
            lookup.insert(norm_key(&art.title), art.slug.clone());
            for alias in &art.aliases {
                lookup.insert(norm_key(alias), art.slug.clone());
            }
        }
        Ok(Self { lookup, titles })
    }

    pub fn resolve(&self, target: &str) -> Option<&str> {
        self.lookup.get(&norm_key(target)).map(String::as_str)
    }

    pub fn title_of(&self, slug: &str) -> Option<&str> {
        self.titles.get(slug).map(String::as_str)
    }
}

pub fn norm_key(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    for ch in s.trim().chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        } else if ch == ' ' || ch == '-' || ch == '_' || ch == '/' {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        }
    }
    out.trim().to_string()
}

pub fn slugify_heading(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_dash = false;
    for ch in s.trim().chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    out.trim_matches('-').to_string()
}

pub fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Parse an article file starting with TOML frontmatter delimited by `+++`.
pub fn parse_article(default_slug: &str, raw: &str) -> Result<Article, String> {
    let trimmed = raw.trim_start_matches('\u{feff}');
    let rest = trimmed
        .strip_prefix("+++\n")
        .or_else(|| trimmed.strip_prefix("+++\r\n"))
        .ok_or_else(|| "missing opening `+++` TOML frontmatter delimiter".to_string())?;
    let (fm_str, body) = if let Some(idx) = rest.find("\n+++\n") {
        (&rest[..idx], &rest[idx + 5..])
    } else if let Some(idx) = rest.find("\r\n+++\r\n") {
        (&rest[..idx], &rest[idx + 7..])
    } else {
        return Err("missing closing `+++` TOML frontmatter delimiter".to_string());
    };

    let fm: Frontmatter = toml::from_str(fm_str).map_err(|e| format!("TOML frontmatter: {e}"))?;
    Ok(Article {
        slug: fm.slug.unwrap_or_else(|| default_slug.to_string()),
        title: fm.title,
        category: fm.category,
        summary: fm.summary,
        aliases: fm.aliases,
        nav_order: fm.nav_order,
        wide: fm.wide,
        infobox: fm.infobox,
        body: body.trim().to_string(),
    })
}

/// Render inline Markdown (bold, italic, inline code, links, wikilinks, footnotes).
pub fn render_inline(
    text: &str,
    source_slug: &str,
    index: &LinkIndex,
    footnote_map: &mut BTreeMap<String, usize>,
    footnote_order: &mut Vec<String>,
    out_links: &mut BTreeSet<String>,
    broken_links: &mut Vec<String>,
) -> String {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut out = String::with_capacity(text.len() + 32);

    while i < n {
        // Inline code: `...`
        if bytes[i] == b'`' {
            if let Some(end) = text[i + 1..].find('`') {
                let code = &text[i + 1..i + 1 + end];
                out.push_str("<code>");
                out.push_str(&escape_html(code));
                out.push_str("</code>");
                i = i + 2 + end;
                continue;
            }
        }

        // Wikilink: [[Target]] or [[Target|Label]] or [[Target#anchor|Label]]
        if i + 1 < n && bytes[i] == b'[' && bytes[i + 1] == b'[' {
            if let Some(end) = text[i + 2..].find("]]") {
                let inner = &text[i + 2..i + 2 + end];
                let (raw_target, explicit_label) = match inner.split_once('|') {
                    Some((t, l)) => (t.trim(), Some(l.trim())),
                    None => (inner.trim(), None),
                };
                let (page_part, anchor_part) = match raw_target.split_once('#') {
                    Some((p, a)) => (p.trim(), Some(a.trim())),
                    None => (raw_target, None),
                };
                if let Some(target_slug) = index.resolve(page_part) {
                    if target_slug != source_slug {
                        out_links.insert(target_slug.to_string());
                    }
                    let label = explicit_label
                        .or_else(|| {
                            if page_part.is_empty() {
                                anchor_part
                            } else {
                                Some(page_part)
                            }
                        })
                        .unwrap_or(target_slug);
                    let href = match anchor_part {
                        Some(a) => format!("{target_slug}.html#{}", slugify_heading(a)),
                        None => format!("{target_slug}.html"),
                    };
                    let label_html = render_wikilink_label(label);
                    if target_slug == source_slug && anchor_part.is_none() {
                        out.push_str("<strong>");
                        out.push_str(&label_html);
                        out.push_str("</strong>");
                    } else {
                        out.push_str(&format!(
                            "<a class=\"wikilink\" href=\"{href}\" data-wiki-slug=\"{target_slug}\">{label_html}</a>"
                        ));
                    }
                } else {
                    broken_links.push(format!("{source_slug}: unresolved wikilink [[{inner}]]"));
                    let label = explicit_label.unwrap_or(raw_target);
                    out.push_str(&format!(
                        "<span class=\"wikilink redlink\" title=\"Page does not exist yet\">{}</span>",
                        escape_html(label)
                    ));
                }
                i = i + 4 + end;
                continue;
            }
        }

        // Footnote reference: [^key]
        if i + 2 < n && bytes[i] == b'[' && bytes[i + 1] == b'^' {
            if let Some(end) = text[i + 2..].find(']') {
                let key = text[i + 2..i + 2 + end].trim().to_string();
                let num = if let Some(&existing) = footnote_map.get(&key) {
                    existing
                } else {
                    let next = footnote_order.len() + 1;
                    footnote_map.insert(key.clone(), next);
                    footnote_order.push(key.clone());
                    next
                };
                out.push_str(&format!(
                    "<sup class=\"reference\" id=\"cite-ref-{num}\"><a href=\"#cite-note-{num}\">[{num}]</a></sup>"
                ));
                i = i + 3 + end;
                continue;
            }
        }

        // Standard Markdown link: [label](url)
        if bytes[i] == b'[' {
            if let Some(close_br) = text[i + 1..].find("](") {
                let label_start = i + 1;
                let label_end = label_start + close_br;
                let url_start = label_end + 2;
                if let Some(close_par) = text[url_start..].find(')') {
                    let label = &text[label_start..label_end];
                    let url = &text[url_start..url_start + close_par];
                    let rendered_label = render_inline(
                        label,
                        source_slug,
                        index,
                        footnote_map,
                        footnote_order,
                        out_links,
                        broken_links,
                    );
                    let is_ext = url.starts_with("http://") || url.starts_with("https://");
                    if is_ext {
                        out.push_str(&format!(
                            "<a class=\"external\" href=\"{}\" target=\"_blank\" rel=\"noopener\">{}</a>",
                            escape_html(url),
                            rendered_label
                        ));
                    } else {
                        out.push_str(&format!(
                            "<a href=\"{}\">{}</a>",
                            escape_html(url),
                            rendered_label
                        ));
                    }
                    i = url_start + close_par + 1;
                    continue;
                }
            }
        }

        // Bold: **...**
        if i + 1 < n && bytes[i] == b'*' && bytes[i + 1] == b'*' {
            if let Some(end) = text[i + 2..].find("**") {
                let inner = &text[i + 2..i + 2 + end];
                let rendered = render_inline(
                    inner,
                    source_slug,
                    index,
                    footnote_map,
                    footnote_order,
                    out_links,
                    broken_links,
                );
                out.push_str("<strong>");
                out.push_str(&rendered);
                out.push_str("</strong>");
                i = i + 4 + end;
                continue;
            }
        }

        // Italic: *...*
        if bytes[i] == b'*' {
            if let Some(end) = text[i + 1..].find('*') {
                let inner = &text[i + 1..i + 1 + end];
                if !inner.is_empty() && !inner.starts_with(' ') && !inner.ends_with(' ') {
                    let rendered = render_inline(
                        inner,
                        source_slug,
                        index,
                        footnote_map,
                        footnote_order,
                        out_links,
                        broken_links,
                    );
                    out.push_str("<em>");
                    out.push_str(&rendered);
                    out.push_str("</em>");
                    i = i + 2 + end;
                    continue;
                }
            }
        }

        // Inline safe HTML tags (<sub>, <sup>, <br>, <span ...>) pass through untouched.
        if bytes[i] == b'<' {
            if let Some(close) = text[i + 1..].find('>') {
                let tag = &text[i..=i + 1 + close];
                if is_allowed_inline_html(tag) {
                    out.push_str(tag);
                    i = i + 2 + close;
                    continue;
                }
            }
        }

        // Regular UTF-8 char
        let ch = text[i..].chars().next().unwrap();
        match ch {
            '&' => {
                // Preserve already-encoded HTML entities like &mdash; or &omega;
                if is_html_entity(&text[i..]) {
                    out.push('&');
                } else {
                    out.push_str("&amp;");
                }
            }
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
        i += ch.len_utf8();
    }

    out
}

fn render_wikilink_label(label: &str) -> String {
    let mut out = String::with_capacity(label.len() + 16);
    let mut rest = label;
    while let Some(start) = rest.find('`') {
        out.push_str(&escape_html(&rest[..start]));
        let after = &rest[start + 1..];
        if let Some(end) = after.find('`') {
            out.push_str("<code>");
            out.push_str(&escape_html(&after[..end]));
            out.push_str("</code>");
            rest = &after[end + 1..];
        } else {
            out.push('`');
            rest = after;
        }
    }
    out.push_str(&escape_html(rest));
    out
}

fn is_allowed_inline_html(tag: &str) -> bool {
    let lower = tag.to_ascii_lowercase();
    lower.starts_with("<sub")
        || lower == "</sub>"
        || lower.starts_with("<sup")
        || lower == "</sup>"
        || lower.starts_with("<code")
        || lower == "</code>"
        || lower.starts_with("<br")
        || lower.starts_with("<span")
        || lower == "</span>"
        || lower.starts_with("<kbd")
        || lower == "</kbd>"
}

fn is_html_entity(s: &str) -> bool {
    let Some(rest) = s.strip_prefix('&') else {
        return false;
    };
    let Some(semi) = rest.find(';') else {
        return false;
    };
    if semi == 0 || semi > 12 {
        return false;
    }
    rest[..semi]
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '#')
}

/// Render full Markdown body into HTML + TOC + resolved footnotes + link diagnostics.
pub fn render_body(body: &str, source_slug: &str, index: &LinkIndex) -> RenderedBody {
    // First pass: extract footnote definitions `[^key]: text`
    let mut footnote_defs: BTreeMap<String, String> = BTreeMap::new();
    let mut content_lines: Vec<&str> = Vec::new();
    for line in body.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("[^") {
            if let Some((key, val)) = rest.split_once("]:") {
                footnote_defs.insert(key.trim().to_string(), val.trim().to_string());
                continue;
            }
        }
        content_lines.push(line);
    }

    let mut html = String::with_capacity(body.len() * 2);
    let mut toc = Vec::new();
    let mut seen_ids: BTreeMap<String, usize> = BTreeMap::new();
    let mut footnote_map: BTreeMap<String, usize> = BTreeMap::new();
    let mut footnote_order: Vec<String> = Vec::new();
    let mut out_links: BTreeSet<String> = BTreeSet::new();
    let mut broken_links: Vec<String> = Vec::new();

    let mut i = 0usize;
    let total = content_lines.len();

    while i < total {
        let line = content_lines[i];
        let trimmed = line.trim();

        if trimmed.is_empty() {
            i += 1;
            continue;
        }

        // Fenced code block ```lang
        if let Some(lang_raw) = trimmed.strip_prefix("```") {
            let lang = lang_raw.trim();
            i += 1;
            let mut code = String::new();
            while i < total && !content_lines[i].trim().starts_with("```") {
                code.push_str(content_lines[i]);
                code.push('\n');
                i += 1;
            }
            if i < total {
                i += 1;
            }
            if lang.is_empty() {
                html.push_str("<pre><code>");
            } else {
                html.push_str(&format!(
                    "<pre><code class=\"language-{}\">",
                    escape_html(lang)
                ));
            }
            html.push_str(&escape_html(code.trim_end_matches('\n')));
            html.push_str("</code></pre>\n");
            continue;
        }

        // Raw HTML block (<figure>, <div>, <video>, <details>, <svg>)
        if trimmed.starts_with("<figure")
            || trimmed.starts_with("<div")
            || trimmed.starts_with("<details")
            || trimmed.starts_with("<video")
            || trimmed.starts_with("<svg")
        {
            while i < total && !content_lines[i].trim().is_empty() {
                let raw_line = content_lines[i];
                if let (Some(open_idx), Some(close_idx)) =
                    (raw_line.find("<figcaption>"), raw_line.find("</figcaption>"))
                {
                    let prefix = &raw_line[..open_idx + "<figcaption>".len()];
                    let inner = &raw_line[open_idx + "<figcaption>".len()..close_idx];
                    let suffix = &raw_line[close_idx..];
                    let rendered = render_inline(
                        inner,
                        source_slug,
                        index,
                        &mut footnote_map,
                        &mut footnote_order,
                        &mut out_links,
                        &mut broken_links,
                    );
                    html.push_str(prefix);
                    html.push_str(&rendered);
                    html.push_str(suffix);
                } else {
                    html.push_str(raw_line);
                }
                html.push('\n');
                i += 1;
            }
            continue;
        }

        // Horizontal rule
        if trimmed == "---" || trimmed == "***" {
            html.push_str("<hr>\n");
            i += 1;
            continue;
        }

        // Heading ## / ### / ####
        if trimmed.starts_with('#') {
            let level = trimmed.chars().take_while(|&c| c == '#').count();
            if (2..=4).contains(&level) && trimmed.as_bytes().get(level) == Some(&b' ') {
                let heading_text = trimmed[level + 1..].trim();
                let base_id = slugify_heading(heading_text);
                let count = seen_ids.entry(base_id.clone()).or_insert(0);
                *count += 1;
                let id = if *count == 1 {
                    base_id
                } else {
                    format!("{base_id}-{}", *count)
                };
                toc.push(TocEntry {
                    level: level as u8,
                    id: id.clone(),
                    text: strip_inline_markup(heading_text),
                });
                let rendered = render_inline(
                    heading_text,
                    source_slug,
                    index,
                    &mut footnote_map,
                    &mut footnote_order,
                    &mut out_links,
                    &mut broken_links,
                );
                html.push_str(&format!(
                    "<h{level} id=\"{id}\">{rendered} <a class=\"anchor-link\" href=\"#{id}\" aria-label=\"Link to section\">#</a></h{level}>\n"
                ));
                i += 1;
                continue;
            }
        }

        // Blockquote >
        if trimmed.starts_with('>') {
            let mut quote_lines = Vec::new();
            while i < total && content_lines[i].trim().starts_with('>') {
                let stripped = content_lines[i]
                    .trim()
                    .trim_start_matches('>')
                    .trim_start();
                quote_lines.push(stripped);
                i += 1;
            }
            let joined = quote_lines.join(" ");
            let rendered = render_inline(
                &joined,
                source_slug,
                index,
                &mut footnote_map,
                &mut footnote_order,
                &mut out_links,
                &mut broken_links,
            );
            html.push_str(&format!("<blockquote><p>{rendered}</p></blockquote>\n"));
            continue;
        }

        // Pipe table
        if trimmed.starts_with('|')
            && i + 1 < total
            && is_table_separator(content_lines[i + 1].trim())
        {
            let headers = split_table_row(trimmed);
            let aligns = parse_table_aligns(content_lines[i + 1].trim());
            i += 2;
            let mut rows = Vec::new();
            while i < total && content_lines[i].trim().starts_with('|') {
                rows.push(split_table_row(content_lines[i].trim()));
                i += 1;
            }
            html.push_str("<div class=\"table-scroll\"><table class=\"wikitable\">\n<thead><tr>");
            for (col_idx, h) in headers.iter().enumerate() {
                let align_attr = align_style(aligns.get(col_idx).copied().unwrap_or(""));
                let cell = render_inline(
                    h,
                    source_slug,
                    index,
                    &mut footnote_map,
                    &mut footnote_order,
                    &mut out_links,
                    &mut broken_links,
                );
                html.push_str(&format!("<th{align_attr}>{cell}</th>"));
            }
            html.push_str("</tr></thead>\n<tbody>\n");
            for row in rows {
                html.push_str("<tr>");
                for (col_idx, c) in row.iter().enumerate() {
                    let align_attr = align_style(aligns.get(col_idx).copied().unwrap_or(""));
                    let cell = render_inline(
                        c,
                        source_slug,
                        index,
                        &mut footnote_map,
                        &mut footnote_order,
                        &mut out_links,
                        &mut broken_links,
                    );
                    html.push_str(&format!("<td{align_attr}>{cell}</td>"));
                }
                html.push_str("</tr>\n");
            }
            html.push_str("</tbody></table></div>\n");
            continue;
        }

        // Unordered list (- or *)
        if trimmed.starts_with("- ") || trimmed.starts_with("* ") {
            html.push_str("<ul>\n");
            while i < total {
                let t = content_lines[i].trim();
                if let Some(item) = t.strip_prefix("- ").or_else(|| t.strip_prefix("* ")) {
                    let rendered = render_inline(
                        item,
                        source_slug,
                        index,
                        &mut footnote_map,
                        &mut footnote_order,
                        &mut out_links,
                        &mut broken_links,
                    );
                    html.push_str(&format!("<li>{rendered}</li>\n"));
                    i += 1;
                } else {
                    break;
                }
            }
            html.push_str("</ul>\n");
            continue;
        }

        // Ordered list (1. 2. ...)
        if strip_ordered_prefix(trimmed).is_some() {
            html.push_str("<ol>\n");
            while i < total {
                let t = content_lines[i].trim();
                if let Some(item) = strip_ordered_prefix(t) {
                    let rendered = render_inline(
                        item,
                        source_slug,
                        index,
                        &mut footnote_map,
                        &mut footnote_order,
                        &mut out_links,
                        &mut broken_links,
                    );
                    html.push_str(&format!("<li>{rendered}</li>\n"));
                    i += 1;
                } else {
                    break;
                }
            }
            html.push_str("</ol>\n");
            continue;
        }

        // Paragraph: consume consecutive prose lines
        let mut para = Vec::new();
        while i < total {
            let t = content_lines[i].trim();
            if t.is_empty()
                || t.starts_with('#')
                || t.starts_with("```")
                || t.starts_with('>')
                || t.starts_with("- ")
                || t.starts_with("* ")
                || t.starts_with('|')
                || t == "---"
                || t == "***"
                || t.starts_with("<figure")
                || t.starts_with("<div")
                || strip_ordered_prefix(t).is_some()
            {
                break;
            }
            para.push(t);
            i += 1;
        }
        let joined = para.join(" ");
        let rendered = render_inline(
            &joined,
            source_slug,
            index,
            &mut footnote_map,
            &mut footnote_order,
            &mut out_links,
            &mut broken_links,
        );
        html.push_str(&format!("<p>{rendered}</p>\n"));
    }

    // Build ordered footnotes
    let mut footnotes = Vec::new();
    for (idx, key) in footnote_order.iter().enumerate() {
        let def = footnote_defs
            .get(key)
            .cloned()
            .unwrap_or_else(|| format!("Missing footnote definition for [^{key}]"));
        let mut dummy_map = BTreeMap::new();
        let mut dummy_order = Vec::new();
        let fn_html = render_inline(
            &def,
            source_slug,
            index,
            &mut dummy_map,
            &mut dummy_order,
            &mut out_links,
            &mut broken_links,
        );
        footnotes.push(Footnote {
            number: idx + 1,
            key: key.clone(),
            html: fn_html,
        });
    }

    RenderedBody {
        html,
        toc,
        footnotes,
        out_links,
        broken_links,
    }
}

fn strip_ordered_prefix(s: &str) -> Option<&str> {
    let digits = s.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits > 0 && s.as_bytes().get(digits) == Some(&b'.') && s.as_bytes().get(digits + 1) == Some(&b' ') {
        Some(s[digits + 2..].trim())
    } else {
        None
    }
}

fn is_table_separator(s: &str) -> bool {
    if !s.starts_with('|') {
        return false;
    }
    let cells = split_table_row(s);
    !cells.is_empty()
        && cells
            .iter()
            .all(|c| !c.is_empty() && c.chars().all(|ch| ch == '-' || ch == ':' || ch == ' '))
}

fn split_table_row(s: &str) -> Vec<String> {
    let trimmed = s.trim();
    let trimmed = trimmed.strip_prefix('|').unwrap_or(trimmed);
    let trimmed = trimmed.strip_suffix('|').unwrap_or(trimmed);

    let mut cells = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = trimmed.chars().collect();
    let mut i = 0usize;
    let mut in_code = false;
    let mut wiki_depth = 0usize;

    while i < chars.len() {
        let ch = chars[i];
        // Escaped pipe `\|` inside a table cell
        if ch == '\\' && i + 1 < chars.len() && chars[i + 1] == '|' {
            cur.push('|');
            i += 2;
            continue;
        }
        if ch == '`' {
            in_code = !in_code;
            cur.push(ch);
            i += 1;
            continue;
        }
        if !in_code && ch == '[' && i + 1 < chars.len() && chars[i + 1] == '[' {
            wiki_depth += 1;
            cur.push('[');
            cur.push('[');
            i += 2;
            continue;
        }
        if !in_code && wiki_depth > 0 && ch == ']' && i + 1 < chars.len() && chars[i + 1] == ']' {
            wiki_depth -= 1;
            cur.push(']');
            cur.push(']');
            i += 2;
            continue;
        }
        if ch == '|' && !in_code && wiki_depth == 0 {
            cells.push(cur.trim().to_string());
            cur.clear();
            i += 1;
            continue;
        }
        cur.push(ch);
        i += 1;
    }
    cells.push(cur.trim().to_string());
    cells
}

fn parse_table_aligns(s: &str) -> Vec<&'static str> {
    split_table_row(s)
        .into_iter()
        .map(|cell| {
            let left = cell.starts_with(':');
            let right = cell.ends_with(':');
            match (left, right) {
                (true, true) => "center",
                (false, true) => "right",
                _ => "",
            }
        })
        .collect()
}

fn align_style(align: &str) -> &'static str {
    match align {
        "center" => " class=\"num ctr\"",
        "right" => " class=\"num\"",
        _ => "",
    }
}

fn strip_inline_markup(s: &str) -> String {
    s.replace('`', "").replace("**", "")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_frontmatter_and_wikilinks() {
        let raw = r#"+++
title = "HullWave"
category = "Solvers"
summary = "Potential flow solver."
aliases = ["hullwave"]
+++
Uses [[SDFBrick|two-level SDF bricks]] and **reverse-mode** `@grad`[^1].

[^1]: Verified via finite differences.
"#;
        let art = parse_article("hullwave", raw).unwrap();
        let other = parse_article(
            "sdf-brick",
            "+++\ntitle = \"SDFBrick\"\ncategory = \"Methods\"\nsummary = \"SDF\"\n+++\nBody",
        )
        .unwrap();
        let idx = LinkIndex::build(&[art.clone(), other]).unwrap();
        let rendered = render_body(&art.body, &art.slug, &idx);
        assert!(rendered.broken_links.is_empty());
        assert!(rendered.out_links.contains("sdf-brick"));
        assert!(rendered.html.contains("data-wiki-slug=\"sdf-brick\""));
        assert_eq!(rendered.footnotes.len(), 1);
    }

    #[test]
    fn table_split_preserves_wikilink_and_escaped_pipes() {
        let row = r#"| 1 | Strip | `lamx seakeeping rao\|roll-opt` | Yes ([[Reverse-mode @grad|@grad]]) | 0.832 |"#;
        let cells = split_table_row(row);
        assert_eq!(cells.len(), 5);
        assert_eq!(cells[2], "`lamx seakeeping rao|roll-opt`");
        assert_eq!(cells[3], "Yes ([[Reverse-mode @grad|@grad]])");
    }
}
