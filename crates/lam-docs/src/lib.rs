//! Wikipedia-style static documentation generator for Laminate Physics.
//!
//! Compiles Markdown articles with TOML frontmatter (`+++ ... +++`), `[[wikilinks]]`,
//! live `{{scorecard.*}}` / `{{manifest.*}}` data macros, infoboxes, backlinks,
//! bottom navboxes, and client-side search & hover preview indices into `docs/wiki/`.

pub mod assets;
pub mod data;
pub mod markdown;
pub mod render;
pub mod results;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use data::RepoMetrics;
use markdown::{Article, LinkIndex, parse_article};
use render::{RenderedSite, render_site};
use results::load_results_manifest;

#[derive(Debug, Clone)]
pub struct BuildReport {
    pub article_count: usize,
    pub broken_links: Vec<String>,
    pub unresolved_macros: Vec<String>,
    pub orphan_slugs: Vec<String>,
    pub written_files: Vec<PathBuf>,
}

/// Locate the repository root by walking up until `laminate.toml` is found.
pub fn find_repo_root(start: &Path) -> Result<PathBuf, String> {
    let mut cur = start.to_path_buf();
    loop {
        if cur.join("laminate.toml").is_file() {
            return Ok(cur);
        }
        if !cur.pop() {
            return Err(format!(
                "could not locate laminate.toml walking up from {}",
                start.display()
            ));
        }
    }
}

/// Load and parse all `.md` articles in `wiki_dir`.
pub fn load_articles(wiki_dir: &Path) -> Result<Vec<Article>, String> {
    let entries = fs::read_dir(wiki_dir)
        .map_err(|e| format!("read wiki dir {}: {e}", wiki_dir.display()))?;
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("md"))
        .collect();
    paths.sort();

    let mut articles = Vec::with_capacity(paths.len());
    for path in paths {
        let raw = fs::read_to_string(&path)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        let slug = path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("non-utf8 filename: {}", path.display()))?;
        let article = parse_article(slug, &raw)
            .map_err(|e| format!("parse {}: {e}", path.display()))?;
        articles.push(article);
    }
    Ok(articles)
}

/// Build the rendered wiki in memory and return both output files and diagnostics.
pub fn compile_wiki(repo_root: &Path, wiki_dir: &Path) -> Result<(RenderedSite, BuildReport), String> {
    let metrics = RepoMetrics::load(repo_root)?;
    let articles = load_articles(wiki_dir)?;
    let index = LinkIndex::build(&articles)?;

    let mut unresolved_macros = Vec::new();
    let expanded_articles: Vec<Article> = articles
        .into_iter()
        .map(|mut art| {
            art.summary = metrics.expand(&art.summary, &art.slug, &mut unresolved_macros);
            art.body = metrics.expand(&art.body, &art.slug, &mut unresolved_macros);
            if let Some(ref mut ib) = art.infobox {
                if let Some(ref mut sub) = ib.subtitle {
                    *sub = metrics.expand(sub, &art.slug, &mut unresolved_macros);
                }
                for row in &mut ib.rows {
                    row.value = metrics.expand(&row.value, &art.slug, &mut unresolved_macros);
                }
            }
            art
        })
        .collect();

    let results_manifest = load_results_manifest(repo_root)?;
    let (site, broken_links, backlinks) =
        render_site(&expanded_articles, &index, &metrics, results_manifest.as_ref());

    let mut orphan_slugs = Vec::new();
    let mut all_targets: BTreeSet<String> = BTreeSet::new();
    for (target, sources) in &backlinks {
        if !sources.is_empty() {
            all_targets.insert(target.clone());
        }
    }
    for art in &expanded_articles {
        if art.slug != "index" && !all_targets.contains(&art.slug) {
            orphan_slugs.push(art.slug.clone());
        }
    }

    let report = BuildReport {
        article_count: expanded_articles.len(),
        broken_links,
        unresolved_macros,
        orphan_slugs,
        written_files: Vec::new(),
    };

    Ok((site, report))
}

/// Write a compiled wiki site cleanly to `out_dir`.
pub fn write_wiki(
    repo_root: &Path,
    wiki_dir: &Path,
    out_dir: &Path,
) -> Result<BuildReport, String> {
    let (site, mut report) = compile_wiki(repo_root, wiki_dir)?;
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("create {}: {e}", out_dir.display()))?;

    let mut expected: BTreeSet<String> = BTreeSet::new();
    for (name, content) in &site.files {
        expected.insert(name.clone());
        let dst = out_dir.join(name);
        fs::write(&dst, content).map_err(|e| format!("write {}: {e}", dst.display()))?;
        report.written_files.push(dst);
    }

    // Remove stale lam-docs generated .html files in out_dir that are no longer part of the wiki.
    // Never touch externally generated or standalone app HTML files (e.g. scorecard.html, results.html, studio.html).
    if let Ok(entries) = fs::read_dir(out_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                if name.ends_with(".html") && !expected.contains(name) {
                    if let Ok(head) = fs::read_to_string(&path) {
                        if head.contains("<!-- Generated by lam-docs") {
                            let _ = fs::remove_file(&path);
                        }
                    }
                }
            }
        }
    }

    Ok(report)
}

/// Compare in-memory rendered output against files already on disk in `out_dir`.
pub fn check_out_dir_sync(
    site: &RenderedSite,
    out_dir: &Path,
) -> Vec<String> {
    let mut diffs = Vec::new();
    let expected: BTreeMap<&str, &str> = site
        .files
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();

    for (name, content) in &expected {
        let path = out_dir.join(name);
        match fs::read_to_string(&path) {
            Ok(on_disk) => {
                if &on_disk != content {
                    diffs.push(format!("{} differs from generated output", path.display()));
                }
            }
            Err(_) => {
                diffs.push(format!("{} is missing on disk", path.display()));
            }
        }
    }
    diffs
}
