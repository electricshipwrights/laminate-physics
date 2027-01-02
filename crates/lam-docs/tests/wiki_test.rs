use std::path::Path;

use lam_docs::{compile_wiki, find_repo_root};

#[test]
fn wiki_links_macros_and_orphans_are_clean() {
    let cwd = std::env::current_dir().expect("cwd");
    let root = find_repo_root(&cwd).expect("find repo root");
    let wiki_dir = root.join("wiki");
    let (site, report) = compile_wiki(&root, &wiki_dir).expect("compile wiki");

    assert!(
        report.article_count >= 10,
        "expected at least 10 wiki articles, got {}",
        report.article_count
    );
    assert!(
        report.broken_links.is_empty(),
        "broken wikilinks found:\n{}",
        report.broken_links.join("\n")
    );
    assert!(
        report.unresolved_macros.is_empty(),
        "unresolved live data macros found:\n{}",
        report.unresolved_macros.join("\n")
    );
    assert!(
        report.orphan_slugs.is_empty(),
        "orphan wiki pages (no incoming wikilinks):\n{}",
        report.orphan_slugs.join("\n")
    );
    assert!(site.files.contains_key("index.html"));
    assert!(site.files.contains_key("results.html"));
    assert!(site.files.contains_key("result-nootka-hullwave.html"));
    assert!(site.files.contains_key("result-vp1304-prop-opt.html"));
    assert!(site.files.contains_key("wiki.css"));
    assert!(site.files.contains_key("wiki.js"));
    assert!(site.files.contains_key("wiki-previews.json"));
    assert!(Path::new(&wiki_dir).is_dir());
}
