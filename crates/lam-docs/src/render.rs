//! HTML page assembly: Vector 2022 shell, infobox, bottom navbox, backlinks,
//! hover preview index (`previews.json`), and inline fallback for `file://` browsing.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

use crate::assets::{WIKI_CSS, WIKI_JS};
use crate::data::RepoMetrics;
use crate::markdown::{Article, LinkIndex, RenderedBody, escape_html, render_body, render_inline};
use crate::results::{ResultsManifest, register_result_previews, render_result_pages};

const CATEGORY_ORDER: &[&str] = &[
    "Portal",
    "Solvers",
    "Methods & Formats",
    "Benchmarks",
    "Verification & Validation",
    "CLI & Workflows",
];

#[derive(Debug, Clone)]
pub struct RenderedSite {
    pub files: BTreeMap<String, String>,
}

#[derive(Debug, Serialize)]
pub struct PreviewFact {
    pub label: String,
    pub value: String,
}

#[derive(Debug, Serialize)]
struct NavItem {
    slug: String,
    title: String,
}

#[derive(Debug, Serialize)]
struct NavGroup {
    category: String,
    items: Vec<NavItem>,
}

#[derive(Debug, Serialize)]
pub struct PreviewEntry {
    pub slug: String,
    pub title: String,
    pub category: String,
    pub summary: String,
    pub aliases: Vec<String>,
    pub facts: Vec<PreviewFact>,
}

pub fn render_site(
    articles: &[Article],
    index: &LinkIndex,
    _metrics: &RepoMetrics,
    results_manifest: Option<&ResultsManifest>,
) -> (RenderedSite, Vec<String>, BTreeMap<String, BTreeSet<String>>) {
    let mut rendered_bodies: BTreeMap<String, RenderedBody> = BTreeMap::new();
    let mut rendered_infoboxes: BTreeMap<String, String> = BTreeMap::new();
    let mut broken_links: Vec<String> = Vec::new();
    let mut backlinks: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    // Pass 1: Render body & infobox for every article so we collect all outgoing links -> backlinks
    for art in articles {
        let mut body_res = render_body(&art.body, &art.slug, index);
        let mut ib_html = String::new();
        if let Some(ref ib) = art.infobox {
            ib_html = render_infobox(
                art,
                ib,
                index,
                &mut body_res.out_links,
                &mut body_res.broken_links,
            );
        }
        for target in &body_res.out_links {
            backlinks
                .entry(target.clone())
                .or_default()
                .insert(art.slug.clone());
        }
        broken_links.extend(body_res.broken_links.iter().cloned());
        rendered_bodies.insert(art.slug.clone(), body_res);
        rendered_infoboxes.insert(art.slug.clone(), ib_html);
    }

    // Build category groups in deterministic Wikipedia navbox order
    let categories = group_by_category(articles);

    // Build previews.json (and compact JS inline fallback so hover previews & search work over file:// too!)
    let mut preview_map: BTreeMap<String, PreviewEntry> = BTreeMap::new();
    for art in articles {
        let facts = art
            .infobox
            .as_ref()
            .map(|ib| {
                ib.rows
                    .iter()
                    .take(3)
                    .map(|r| PreviewFact {
                        label: r.label.clone(),
                        value: strip_markup_for_preview(&r.value),
                    })
                    .collect()
            })
            .unwrap_or_default();
        preview_map.insert(
            art.slug.clone(),
            PreviewEntry {
                slug: art.slug.clone(),
                title: art.title.clone(),
                category: art.category.clone(),
                summary: strip_markup_for_preview(&art.summary),
                aliases: art.aliases.clone(),
                facts,
            },
        );
    }
    // Also register standalone interactive/generated wiki-chrome pages in the search index
    preview_map.insert(
        "scorecard".to_string(),
        PreviewEntry {
            slug: "scorecard".to_string(),
            title: "Mean V Validation Scorecard".to_string(),
            category: "Verification & Validation".to_string(),
            summary: "Full continuous Mean V validation scorecard across every solver, blind/calibration split, L1-L5 measurement level, and per-suite breakdown.".to_string(),
            aliases: vec!["scorecard".to_string(), "mean v grid".to_string(), "suites".to_string()],
            facts: vec![],
        },
    );
    preview_map.insert(
        "results".to_string(),
        PreviewEntry {
            slug: "results".to_string(),
            title: "Interactive 3D Results".to_string(),
            category: "Interactive Tools".to_string(),
            summary: "Live WebGL2 SDFBrick and 6-DOF free-surface raymarch viewer for Nootka Princess, Larry catamaran/T-foil, and VP1304 propeller/rudder simulations.".to_string(),
            aliases: vec!["results".to_string(), "3d viewer".to_string(), "nootka".to_string(), "larry".to_string(), "webgl".to_string()],
            facts: vec![],
        },
    );

    // Register all individual 3D result pages into the search & hover preview index
    if let Some(rm) = results_manifest {
        register_result_previews(rm, &mut preview_map);
    }

    let mut nav_groups: Vec<NavGroup> = categories
        .iter()
        .filter(|(cat, _)| cat != "Portal")
        .map(|(cat, list)| NavGroup {
            category: cat.clone(),
            items: list
                .iter()
                .map(|a| NavItem {
                    slug: a.slug.clone(),
                    title: a.title.clone(),
                })
                .collect(),
        })
        .collect();
    if let Some(rm) = results_manifest {
        nav_groups.push(NavGroup {
            category: "3D Results".to_string(),
            items: rm
                .cases
                .iter()
                .map(|c| NavItem {
                    slug: format!("result-{}", c.id),
                    title: c.short_title.clone(),
                })
                .collect(),
        });
    }

    let previews_json =
        serde_json::to_string_pretty(&preview_map).unwrap_or_else(|_| "{}".to_string());
    let previews_js = format!(
        "window.__WIKI_INDEX__ = {};\nwindow.__WIKI_NAV__ = {};\n",
        serde_json::to_string(&preview_map).unwrap_or_else(|_| "{}".to_string()),
        serde_json::to_string(&nav_groups).unwrap_or_else(|_| "[]".to_string()),
    );

    // Pass 2: Assemble full HTML pages
    let mut files = BTreeMap::new();
    files.insert("wiki.css".to_string(), WIKI_CSS.to_string());
    files.insert("wiki.js".to_string(), format!("{previews_js}\n{WIKI_JS}"));
    files.insert("wiki-previews.json".to_string(), previews_json);

    for art in articles {
        let body = &rendered_bodies[&art.slug];
        let ib_html = &rendered_infoboxes[&art.slug];
        let bl = backlinks.get(&art.slug);
        let page_html = render_page(art, body, ib_html, &categories, bl, index, results_manifest);
        files.insert(format!("{}.html", art.slug), page_html);
    }

    if let Some(rm) = results_manifest {
        render_result_pages(rm, &categories, &mut files);
    }

    (RenderedSite { files }, broken_links, backlinks)
}

fn group_by_category(articles: &[Article]) -> Vec<(String, Vec<&Article>)> {
    let mut map: BTreeMap<String, Vec<&Article>> = BTreeMap::new();
    for art in articles {
        map.entry(art.category.clone()).or_default().push(art);
    }
    for list in map.values_mut() {
        list.sort_by(|a, b| a.nav_order.cmp(&b.nav_order).then_with(|| a.title.cmp(&b.title)));
    }
    let mut ordered = Vec::new();
    for &cat in CATEGORY_ORDER {
        if let Some(list) = map.remove(cat) {
            ordered.push((cat.to_string(), list));
        }
    }
    for (cat, list) in map {
        ordered.push((cat, list));
    }
    ordered
}

fn render_infobox(
    art: &Article,
    ib: &crate::markdown::Infobox,
    index: &LinkIndex,
    out_links: &mut BTreeSet<String>,
    broken_links: &mut Vec<String>,
) -> String {
    let mut out = String::from("<aside class=\"infobox\" aria-label=\"Summary infobox\">\n");
    let heading = ib.title.as_deref().unwrap_or(&art.title);
    out.push_str(&format!(
        "<div class=\"infobox-title\">{}</div>\n",
        escape_html(heading)
    ));
    if let Some(ref sub) = ib.subtitle {
        out.push_str(&format!(
            "<div class=\"infobox-sub\">{}</div>\n",
            escape_html(sub)
        ));
    }
    if let Some(ref img) = ib.image {
        out.push_str("<div class=\"infobox-media\">");
        out.push_str(&format!(
            "<img src=\"{}\" alt=\"{}\">",
            escape_html(img),
            escape_html(heading)
        ));
        if let Some(ref cap) = ib.caption {
            out.push_str(&format!(
                "<div class=\"infobox-caption\">{}</div>",
                escape_html(cap)
            ));
        }
        out.push_str("</div>\n");
    }
    if !ib.rows.is_empty() {
        out.push_str("<table><tbody>\n");
        let mut fn_map = BTreeMap::new();
        let mut fn_order = Vec::new();
        for row in &ib.rows {
            let val_html = render_inline(
                &row.value,
                &art.slug,
                index,
                &mut fn_map,
                &mut fn_order,
                out_links,
                broken_links,
            );
            out.push_str(&format!(
                "<tr><th scope=\"row\">{}</th><td>{val_html}</td></tr>\n",
                escape_html(&row.label)
            ));
        }
        out.push_str("</tbody></table>\n");
    }
    out.push_str("</aside>\n");
    out
}

fn render_page(
    art: &Article,
    body: &RenderedBody,
    infobox_html: &str,
    categories: &[(String, Vec<&Article>)],
    backlinks: Option<&BTreeSet<String>>,
    index: &LinkIndex,
    results_manifest: Option<&ResultsManifest>,
) -> String {
    let page_title = if art.slug == "index" {
        "Laminate Physics Wiki".to_string()
    } else {
        format!("{} — Laminate Physics Wiki", art.title)
    };

    // Sidebar TOC
    let mut toc_html = String::new();
    if !body.toc.is_empty() {
        toc_html.push_str("<div class=\"sidebar-section\">\n<div class=\"sidebar-heading\">Contents</div>\n<ul class=\"toc-list\">\n");
        for entry in &body.toc {
            toc_html.push_str(&format!(
                "<li class=\"toc-l{}\"><a href=\"#{}\">{}</a></li>\n",
                entry.level,
                entry.id,
                escape_html(&entry.text)
            ));
        }
        if !body.footnotes.is_empty() {
            toc_html.push_str("<li class=\"toc-l2\"><a href=\"#references\">References</a></li>\n");
        }
        toc_html.push_str("</ul>\n</div>\n");
    }

    // Sidebar Browse
    let mut browse_html = String::from("<div class=\"sidebar-section\">\n<div class=\"sidebar-heading\">Topics</div>\n");
    for (cat, list) in categories {
        if cat == "Portal" {
            continue;
        }
        browse_html.push_str(&format!(
            "<div class=\"browse-group\"><div class=\"browse-group-title\">{}</div><ul class=\"browse-list\">",
            escape_html(cat)
        ));
        for item in list {
            if item.slug == art.slug {
                browse_html.push_str(&format!(
                    "<li><a class=\"current\" href=\"{}.html\" aria-current=\"page\">{}</a></li>",
                    item.slug,
                    escape_html(&item.title)
                ));
            } else {
                browse_html.push_str(&format!(
                    "<li><a class=\"wikilink\" href=\"{}.html\" data-wiki-slug=\"{}\">{}</a></li>",
                    item.slug,
                    item.slug,
                    escape_html(&item.title)
                ));
            }
        }
        browse_html.push_str("</ul></div>\n");
    }
    browse_html.push_str("</div>\n");

    // References section
    let mut refs_html = String::new();
    if !body.footnotes.is_empty() {
        refs_html.push_str("<h2 id=\"references\">References <a class=\"anchor-link\" href=\"#references\">#</a></h2>\n<ol class=\"references-list\">\n");
        for f in &body.footnotes {
            refs_html.push_str(&format!(
                "<li id=\"cite-note-{0}\"><a class=\"cite-back\" href=\"#cite-ref-{0}\" aria-label=\"Jump up\">^</a> {1}</li>\n",
                f.number, f.html
            ));
        }
        refs_html.push_str("</ol>\n");
    }

    // Backlinks ("What links here")
    let mut backlinks_html = String::new();
    if let Some(bl) = backlinks {
        if !bl.is_empty() {
            backlinks_html.push_str("<div class=\"backlinks-box\"><strong>What links here:</strong> <ul class=\"backlinks-list\">");
            for src_slug in bl {
                let src_title = index.title_of(src_slug).unwrap_or(src_slug);
                backlinks_html.push_str(&format!(
                    "<li><a class=\"wikilink\" href=\"{src_slug}.html\" data-wiki-slug=\"{src_slug}\">{}</a></li>",
                    escape_html(src_title)
                ));
            }
            backlinks_html.push_str("</ul></div>\n");
        }
    }

    // Bottom Wikipedia Navbox
    let mut navbox_html = String::from(
        "<nav class=\"navbox\" aria-label=\"Wiki directory\">\n<div class=\"navbox-title\"><a href=\"index.html\">Laminate Physics Wiki</a></div>\n<table><tbody>\n",
    );
    for (cat, list) in categories {
        if cat == "Portal" {
            continue;
        }
        navbox_html.push_str(&format!(
            "<tr><th scope=\"row\">{}</th><td class=\"navbox-items\">",
            escape_html(cat)
        ));
        for item in list {
            if item.slug == art.slug {
                navbox_html.push_str(&format!("<span><strong>{}</strong></span>", escape_html(&item.title)));
            } else {
                navbox_html.push_str(&format!(
                    "<span><a class=\"wikilink\" href=\"{}.html\" data-wiki-slug=\"{}\">{}</a></span>",
                    item.slug,
                    item.slug,
                    escape_html(&item.title)
                ));
            }
        }
        navbox_html.push_str("</td></tr>\n");
    }
    if let Some(rm) = results_manifest {
        navbox_html.push_str(
            "<tr><th scope=\"row\"><a href=\"results.html\">3D Results</a></th><td class=\"navbox-items\">",
        );
        for c in &rm.cases {
            let slug = format!("result-{}", c.id);
            navbox_html.push_str(&format!(
                "<span><a class=\"wikilink\" href=\"{slug}.html\" data-wiki-slug=\"{slug}\">{}</a></span>",
                escape_html(&c.short_title)
            ));
        }
        navbox_html.push_str("</td></tr>\n");
    }
    navbox_html.push_str("</tbody></table>\n</nav>\n");

    let article_class = if art.wide {
        "wiki-article wide"
    } else {
        "wiki-article"
    };

    format!(
        r#"<!DOCTYPE html>
<!-- Generated by lam-docs from wiki/{slug}.md. Do not edit by hand. -->
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{page_title}</title>
<meta name="description" content="{meta_desc}">
<link rel="stylesheet" href="wiki.css">
</head>
<body>

<header class="wiki-header">
  <div class="wiki-header-inner">
    <a class="wiki-wordmark" href="index.html">
      <strong>Laminate Physics</strong>
      <span>Hydrodynamics Wiki</span>
    </a>
    <div class="wiki-search-wrap" role="search">
      <input id="wiki-search" class="wiki-search-input" type="search" placeholder="Search wiki articles…" autocomplete="off" aria-label="Search wiki">
      <span class="wiki-search-kbd" aria-hidden="true">/</span>
      <div id="wiki-search-results" class="wiki-search-results" role="listbox"></div>
    </div>
    <nav class="wiki-top-links" aria-label="Project links">
      <a href="results.html">3D Results</a>
      <a href="scorecard.html">Scorecard</a>
      <a href="sdf-brick-explorer.html">SDF Explorer</a>
      <a class="external" href="https://github.com/electricshipwrights/laminate-physics" target="_blank" rel="noopener">GitHub</a>
      <button id="wiki-theme-toggle" class="theme-btn" type="button" aria-label="Toggle color theme">Dark</button>
    </nav>
  </div>
</header>

<div class="wiki-shell">
  <aside class="wiki-sidebar" aria-label="Navigation">
    {toc_html}
    {browse_html}
  </aside>

  <main class="{article_class}">
    <div class="article-header">
      <h1>{title}</h1>
    </div>
    <p class="site-sub">From Laminate Physics Wiki &middot; {category}</p>

    <div class="article-body">
      {infobox_html}
      {body_html}
      {refs_html}
    </div>

    {backlinks_html}
    {navbox_html}

    <div class="catlinks">
      <strong>Category:</strong> {category} &middot;
      <strong>Source:</strong> <a class="external" href="https://github.com/electricshipwrights/laminate-physics/blob/main/wiki/{slug}.md" target="_blank" rel="noopener"><code>wiki/{slug}.md</code></a>
    </div>
    <footer class="wiki-footer">
      Generated from Markdown sources and live <code>validation/scorecard.json</code> metrics via <code>bazel run //crates/lam-docs:lam_docs_bin -- build</code>.
    </footer>
  </main>
</div>

<script src="wiki.js"></script>
</body>
</html>
"#,
        page_title = escape_html(&page_title),
        meta_desc = escape_html(&strip_markup_for_preview(&art.summary)),
        title = escape_html(&art.title),
        category = escape_html(&art.category),
        body_html = body.html,
        slug = art.slug,
    )
}

fn strip_markup_for_preview(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(start) = rest.find("[[") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        if let Some(end) = after.find("]]") {
            let inner = &after[..end];
            let label = match inner.split_once('|') {
                Some((_, l)) => l.trim(),
                None => inner.split('#').next().unwrap_or(inner).trim(),
            };
            out.push_str(label);
            rest = &after[end + 2..];
        } else {
            out.push_str("[[");
            rest = after;
        }
    }
    out.push_str(rest);
    out.replace('`', "").replace("**", "").replace('*', "")
}
