//! Embedded Wikipedia Vector 2022–inspired stylesheet and lightweight client JS
//! (instant search, hover link previews, scroll-spy TOC, light/dark toggle).

pub const WIKI_CSS: &str = r#"/* Laminate Physics Wiki — Wikipedia Vector 2022–inspired flat encyclopedic theme */
:root {
  color-scheme: light dark;
  --bg: #ffffff;
  --bg-subtle: #f8f9fa;
  --bg-hover: #eaecf0;
  --ink: #202122;
  --ink-muted: #54595d;
  --ink-subtle: #72777d;
  --border: #c8ccd1;
  --border-subtle: #eaecf0;
  --link: #0645ad;
  --link-hover: #3366cc;
  --link-visited: #0b0080;
  --redlink: #b32424;
  --code-bg: #f8f9fa;
  --infobox-head: #eaecf0;
  --navbox-head: #eaecf0;
  --navbox-group: #f1f3f5;
  --accent-line: #a2a9b1;
  --accent-soft: #eaf3ff;
  --ok-fg: #14866d;
  --warn-fg: #ac6600;
  --bad-fg: #b32424;
  --bad-bg: #fee7e6;
  --bad-bd: #d33;
  --shadow: 0 4px 16px rgba(0, 0, 0, 0.12);

  --serif: "Linux Libertine", "Georgia", "Times New Roman", serif;
  --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  --mono: ui-monospace, SFMono-Regular, "JetBrains Mono", "SF Mono", Menlo, Consolas, monospace;
}

@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #101418;
    --bg-subtle: #181d23;
    --bg-hover: #222933;
    --ink: #eaecf0;
    --ink-muted: #a2a9b1;
    --ink-subtle: #7d8590;
    --border: #38424d;
    --border-subtle: #252c35;
    --link: #6b9eff;
    --link-hover: #99bdff;
    --link-visited: #b39ddb;
    --redlink: #ff8a8a;
    --code-bg: #161b22;
    --infobox-head: #202730;
    --navbox-head: #202730;
    --navbox-group: #1a2028;
    --accent-line: #495462;
    --accent-soft: rgba(107, 158, 255, 0.14);
    --ok-fg: #34d399;
    --warn-fg: #fbbf24;
    --bad-fg: #fda4af;
    --bad-bg: rgba(244, 63, 94, 0.16);
    --bad-bd: #881337;
    --shadow: 0 6px 22px rgba(0, 0, 0, 0.48);
  }
}

:root[data-theme="dark"] {
  --bg: #101418;
  --bg-subtle: #181d23;
  --bg-hover: #222933;
  --ink: #eaecf0;
  --ink-muted: #a2a9b1;
  --ink-subtle: #7d8590;
  --border: #38424d;
  --border-subtle: #252c35;
  --link: #6b9eff;
  --link-hover: #99bdff;
  --link-visited: #b39ddb;
  --redlink: #ff8a8a;
  --code-bg: #161b22;
  --infobox-head: #202730;
  --navbox-head: #202730;
  --navbox-group: #1a2028;
  --accent-line: #495462;
  --accent-soft: rgba(107, 158, 255, 0.14);
  --ok-fg: #34d399;
  --warn-fg: #fbbf24;
  --bad-fg: #fda4af;
  --bad-bg: rgba(244, 63, 94, 0.16);
  --bad-bd: #881337;
  --shadow: 0 6px 22px rgba(0, 0, 0, 0.48);
}

* { box-sizing: border-box; min-width: 0; }
html { scroll-behavior: smooth; scroll-padding-top: 64px; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 15px/1.62 var(--sans);
  -webkit-font-smoothing: antialiased;
}

a { color: var(--link); text-decoration: none; }
a:hover { color: var(--link-hover); text-decoration: underline; }
a.wikilink:visited { color: var(--link-visited); }
a.external::after {
  content: " ↗";
  font-size: 0.78em;
  opacity: 0.75;
}
.redlink { color: var(--redlink); border-bottom: 1px dashed var(--redlink); cursor: help; }

/* Minimal flat Wikipedia-style top header */
.wiki-header {
  position: sticky;
  top: 0;
  z-index: 40;
  background: var(--bg);
  border-bottom: 1px solid var(--border-subtle);
}
.wiki-header-inner {
  max-width: 1280px;
  margin: 0 auto;
  padding: 8px 20px;
  display: flex;
  align-items: center;
  gap: 16px;
  flex-wrap: wrap;
}
.wiki-wordmark {
  display: inline-flex;
  flex-direction: column;
  text-decoration: none !important;
  color: var(--ink) !important;
  line-height: 1.1;
  margin-right: 6px;
}
.wiki-wordmark strong {
  font-family: var(--serif);
  font-size: 18px;
  font-weight: 600;
  letter-spacing: -0.01em;
}
.wiki-wordmark span {
  font-size: 11px;
  color: var(--ink-muted);
}

/* Search box */
.wiki-search-wrap {
  position: relative;
  flex: 1 1 260px;
  max-width: 420px;
}
.wiki-search-input {
  width: 100%;
  padding: 6px 34px 6px 10px;
  border: 1px solid var(--border);
  border-radius: 2px;
  background: var(--bg);
  color: var(--ink);
  font: 13.5px/1.3 var(--sans);
}
.wiki-search-input:focus {
  outline: 2px solid var(--link);
  outline-offset: -1px;
  border-color: var(--link);
}
.wiki-search-kbd {
  position: absolute;
  right: 8px;
  top: 50%;
  transform: translateY(-50%);
  font: 11px/1 var(--mono);
  color: var(--ink-subtle);
  border: 1px solid var(--border);
  border-radius: 2px;
  padding: 2px 5px;
  pointer-events: none;
}
.wiki-search-results {
  position: absolute;
  left: 0;
  right: 0;
  top: calc(100% + 4px);
  background: var(--bg);
  border: 1px solid var(--border);
  box-shadow: var(--shadow);
  z-index: 60;
  max-height: 360px;
  overflow-y: auto;
  display: none;
}
.wiki-search-results.open { display: block; }
.wiki-search-item {
  display: block;
  padding: 8px 10px;
  border-bottom: 1px solid var(--border-subtle);
  color: var(--ink) !important;
  text-decoration: none !important;
}
.wiki-search-item:last-child { border-bottom: 0; }
.wiki-search-item:hover,
.wiki-search-item.active { background: var(--bg-hover); }
.wiki-search-title { font-weight: 600; font-size: 13.5px; color: var(--link); }
.wiki-search-cat {
  font-size: 11px;
  color: var(--ink-muted);
  margin-left: 6px;
}
.wiki-search-desc {
  font-size: 12.5px;
  color: var(--ink-muted);
  margin-top: 2px;
  line-height: 1.35;
}

.wiki-top-links {
  margin-left: auto;
  display: flex;
  align-items: center;
  gap: 12px;
  font-size: 13px;
  flex-wrap: wrap;
}
.wiki-top-links a { color: var(--ink-muted); }
.wiki-top-links a:hover { color: var(--link); }
.wiki-top-links a.active { color: var(--ink); font-weight: 700; }
.theme-btn {
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-radius: 2px;
  color: var(--ink);
  font: 12px/1 var(--sans);
  padding: 5px 8px;
  cursor: pointer;
}
.theme-btn:hover { background: var(--bg-hover); }

/* Vector 2022 shell: sticky left rail + wide central article */
.wiki-shell {
  max-width: 1280px;
  margin: 0 auto;
  padding: 18px 20px 56px;
  display: grid;
  grid-template-columns: 210px minmax(0, 1fr);
  gap: 32px;
  align-items: start;
}

.wiki-sidebar {
  position: sticky;
  top: 64px;
  max-height: calc(100vh - 80px);
  overflow-y: auto;
  font-size: 13px;
  padding-right: 10px;
}
.sidebar-section { margin-bottom: 20px; }
.sidebar-heading {
  font-size: 12px;
  font-weight: 700;
  color: var(--ink);
  border-bottom: 1px solid var(--border-subtle);
  padding-bottom: 4px;
  margin: 0 0 8px;
}
.toc-list, .browse-list {
  list-style: none;
  margin: 0;
  padding: 0;
}
.toc-list li { margin: 3px 0; }
.toc-list li.toc-l3 { padding-left: 12px; font-size: 12.5px; }
.toc-list li.toc-l4 { padding-left: 22px; font-size: 12px; }
.toc-list a {
  display: block;
  padding: 2px 0;
  color: var(--link);
}
.toc-list a.active {
  color: var(--ink);
  font-weight: 700;
}
.browse-group { margin-bottom: 10px; }
.browse-group-title {
  font-size: 11px;
  font-weight: 600;
  color: var(--ink-subtle);
  text-transform: uppercase;
  letter-spacing: 0.04em;
  margin-bottom: 3px;
}
.browse-list li { margin: 2px 0; }
.browse-list a.current {
  color: var(--ink);
  font-weight: 700;
  text-decoration: none;
}

/* Main Article */
.wiki-article {
  max-width: 920px;
}
.wiki-article.wide {
  max-width: none;
}
.article-header {
  border-bottom: 1px solid var(--accent-line);
  padding-bottom: 6px;
  margin-bottom: 8px;
}
.article-header h1 {
  font-family: var(--serif);
  font-size: clamp(26px, 3vw, 33px);
  font-weight: 400;
  line-height: 1.2;
  margin: 0;
}
.site-sub {
  font-size: 12.5px;
  color: var(--ink-muted);
  margin: 0 0 14px;
}

/* Right-floated Wikipedia Infobox */
.infobox {
  float: right;
  clear: right;
  width: 295px;
  margin: 0 0 16px 24px;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  font-size: 13px;
  line-height: 1.45;
  border-collapse: collapse;
}
.infobox-title {
  background: var(--infobox-head);
  font-weight: 700;
  font-size: 14.5px;
  text-align: center;
  padding: 7px 10px;
  border-bottom: 1px solid var(--border);
}
.infobox-sub {
  background: var(--bg-subtle);
  color: var(--ink-muted);
  font-size: 12px;
  text-align: center;
  padding: 4px 10px;
  border-bottom: 1px solid var(--border-subtle);
}
.infobox-media {
  padding: 8px;
  text-align: center;
  border-bottom: 1px solid var(--border-subtle);
}
.infobox-media img {
  max-width: 100%;
  height: auto;
  display: block;
  margin: 0 auto;
}
.infobox-caption {
  font-size: 11.5px;
  color: var(--ink-muted);
  margin-top: 4px;
}
.infobox table {
  width: 100%;
  border-collapse: collapse;
}
.infobox th, .infobox td {
  padding: 5px 8px;
  vertical-align: top;
  border-bottom: 1px solid var(--border-subtle);
  text-align: left;
}
.infobox tr:last-child th,
.infobox tr:last-child td { border-bottom: 0; }
.infobox th {
  width: 38%;
  font-weight: 600;
  color: var(--ink-muted);
}

/* Prose typography */
.article-body::after {
  content: "";
  display: table;
  clear: both;
}
.article-body h2 {
  font-family: var(--serif);
  font-size: 22px;
  font-weight: 400;
  border-bottom: 1px solid var(--border);
  padding-bottom: 3px;
  margin: 26px 0 10px;
  overflow: hidden; /* prevents border colliding cleanly with float */
}
.article-body h3 {
  font-size: 16.5px;
  font-weight: 700;
  margin: 18px 0 8px;
}
.article-body h4 {
  font-size: 14.5px;
  font-weight: 700;
  margin: 14px 0 6px;
}
.anchor-link {
  opacity: 0;
  font-family: var(--sans);
  font-size: 0.72em;
  color: var(--ink-subtle);
  margin-left: 4px;
  text-decoration: none !important;
}
h2:hover .anchor-link, h3:hover .anchor-link, h4:hover .anchor-link { opacity: 0.9; }

.article-body p { margin: 0 0 11px; }
.article-body ul, .article-body ol {
  margin: 0 0 12px;
  padding-left: 22px;
}
.article-body li { margin: 3px 0; }
.article-body blockquote {
  margin: 12px 0;
  padding: 6px 14px;
  border-left: 3px solid var(--border);
  background: var(--bg-subtle);
  color: var(--ink-muted);
}
.article-body blockquote p:last-child { margin-bottom: 0; }
.article-body hr {
  border: 0;
  border-top: 1px solid var(--border-subtle);
  margin: 20px 0;
}

code {
  font: 13px/1.4 var(--mono);
  background: var(--code-bg);
  border: 1px solid var(--border-subtle);
  border-radius: 2px;
  padding: 1px 4px;
  overflow-wrap: anywhere;
}
pre {
  background: var(--code-bg);
  border: 1px solid var(--border);
  border-radius: 2px;
  padding: 11px 14px;
  overflow-x: auto;
  margin: 10px 0 14px;
  font: 12.5px/1.5 var(--mono);
}
pre code {
  background: none;
  border: 0;
  padding: 0;
  overflow-wrap: normal;
}

/* Wikitable */
.table-scroll { overflow-x: auto; margin: 10px 0 16px; }
table.wikitable {
  border-collapse: collapse;
  background: var(--bg);
  border: 1px solid var(--border);
  font-size: 13.5px;
  width: 100%;
}
table.wikitable th, table.wikitable td {
  border: 1px solid var(--border);
  padding: 6px 9px;
  text-align: left;
  vertical-align: top;
}
table.wikitable th {
  background: var(--bg-subtle);
  font-weight: 600;
}
table.wikitable code {
  overflow-wrap: normal;
  word-break: normal;
}
table.wikitable td > code:only-child,
table.wikitable td > strong > code:only-child {
  white-space: nowrap;
}
table.wikitable .num { text-align: right; font-variant-numeric: tabular-nums; }
table.wikitable .ctr { text-align: center; }

/* Media figures (Wikipedia thumb style) */
figure.wiki-thumb {
  margin: 12px 0 16px;
  padding: 6px;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  max-width: 660px;
}
figure.wiki-thumb video,
figure.wiki-thumb img {
  display: block;
  width: 100%;
  height: auto;
  background: #000;
}
figure.wiki-thumb figcaption {
  font-size: 12.5px;
  color: var(--ink-muted);
  margin-top: 6px;
  line-height: 1.45;
}

/* References / Footnotes */
sup.reference { font-size: 0.78em; line-height: 0; }
.references-list {
  font-size: 13px;
  color: var(--ink-muted);
  padding-left: 22px;
}
.references-list li { margin: 4px 0; }
.cite-back { font-size: 11px; margin-right: 4px; }

/* Backlinks ("What links here") */
.backlinks-box {
  margin-top: 26px;
  padding-top: 10px;
  border-top: 1px solid var(--border-subtle);
  font-size: 13px;
  color: var(--ink-muted);
}
.backlinks-box strong { color: var(--ink); }
.backlinks-list {
  display: inline;
  margin: 0;
  padding: 0;
  list-style: none;
}
.backlinks-list li { display: inline; }
.backlinks-list li + li::before { content: " · "; color: var(--ink-subtle); }

/* Wikipedia Bottom Navbox */
.navbox {
  margin-top: 24px;
  border: 1px solid var(--border);
  background: var(--bg);
  font-size: 12.5px;
}
.navbox-title {
  background: var(--navbox-head);
  text-align: center;
  font-weight: 700;
  padding: 6px 10px;
  border-bottom: 1px solid var(--border);
}
.navbox table {
  width: 100%;
  border-collapse: collapse;
}
.navbox th, .navbox td {
  padding: 5px 10px;
  border-bottom: 1px solid var(--border-subtle);
  vertical-align: top;
}
.navbox tr:last-child th, .navbox tr:last-child td { border-bottom: 0; }
.navbox th {
  width: 145px;
  background: var(--navbox-group);
  text-align: right;
  font-weight: 600;
  color: var(--ink-muted);
  border-right: 1px solid var(--border-subtle);
}
.navbox-items span + span::before { content: " · "; color: var(--ink-subtle); }

/* Category bar */
.catlinks {
  margin-top: 14px;
  padding: 7px 10px;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  font-size: 12.5px;
  color: var(--ink-muted);
}
.wiki-footer {
  margin-top: 20px;
  font-size: 12px;
  color: var(--ink-subtle);
}

/* Wikipedia Page Previews popover */
.wiki-preview-card {
  position: fixed;
  z-index: 80;
  width: 320px;
  background: var(--bg);
  border: 1px solid var(--border);
  box-shadow: var(--shadow);
  padding: 11px 13px;
  font-size: 13px;
  line-height: 1.45;
  pointer-events: none;
  opacity: 0;
  transform: translateY(3px);
  transition: opacity 0.12s ease, transform 0.12s ease;
}
.wiki-preview-card.visible {
  opacity: 1;
  transform: translateY(0);
}
.wiki-preview-cat {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--ink-subtle);
}
.wiki-preview-title {
  font-family: var(--serif);
  font-size: 17px;
  margin: 1px 0 5px;
  color: var(--ink);
}
.wiki-preview-summary {
  margin: 0;
  color: var(--ink-muted);
}
.wiki-preview-facts {
  margin: 8px 0 0;
  padding-top: 6px;
  border-top: 1px solid var(--border-subtle);
  font-size: 12px;
  color: var(--ink-muted);
}
.wiki-preview-facts div { margin: 2px 0; }
.wiki-preview-facts strong { color: var(--ink); }

@media (max-width: 960px) {
  .wiki-shell {
    grid-template-columns: minmax(0, 1fr);
    gap: 16px;
  }
  .wiki-sidebar {
    position: static;
    max-height: none;
    border-bottom: 1px solid var(--border-subtle);
    padding-bottom: 10px;
  }
  .infobox {
    float: none;
    width: 100%;
    margin: 0 0 16px 0;
  }
  .navbox th { width: 110px; text-align: left; }
}
"#;

pub const WIKI_JS: &str = r#"// Laminate Physics Wiki — instant search, Wikipedia-style hover previews, TOC scroll-spy, theme toggle
(function () {
  "use strict";

  // 1. Light / Dark theme toggle
  var root = document.documentElement;
  var savedTheme = localStorage.getItem("lam_wiki_theme");
  if (savedTheme === "light" || savedTheme === "dark") {
    root.setAttribute("data-theme", savedTheme);
  }
  var themeBtn = document.getElementById("wiki-theme-toggle");
  function updateThemeLabel() {
    if (!themeBtn) return;
    var cur = root.getAttribute("data-theme");
    var dark = cur === "dark" || (!cur && window.matchMedia("(prefers-color-scheme: dark)").matches);
    themeBtn.textContent = dark ? "Light" : "Dark";
  }
  updateThemeLabel();
  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      var cur = root.getAttribute("data-theme");
      var dark = cur === "dark" || (!cur && window.matchMedia("(prefers-color-scheme: dark)").matches);
      var next = dark ? "light" : "dark";
      root.setAttribute("data-theme", next);
      localStorage.setItem("lam_wiki_theme", next);
      updateThemeLabel();
    });
  }

  // 2. Load previews & search data lazily (also works via inline fallback for file:// viewing)
  var indexData = window.__WIKI_INDEX__ || null;
  function loadIndex(cb) {
    if (indexData) return cb(indexData);
    fetch("wiki-previews.json")
      .then(function (r) { return r.json(); })
      .then(function (d) { indexData = d; cb(d); })
      .catch(function () {});
  }

  // 2.5 Hydrate shared Topics sidebar & bottom Navbox on standalone wiki-chrome pages (scorecard.html, results.html)
  var navGroups = window.__WIKI_NAV__ || null;
  if (navGroups) {
    var topicsMount = document.getElementById("wiki-topics-mount");
    if (topicsMount) {
      topicsMount.innerHTML =
        '<div class="sidebar-section"><div class="sidebar-heading">Topics</div>' +
        navGroups
          .map(function (g) {
            return (
              '<div class="browse-group"><div class="browse-group-title">' +
              escapeHtml(g.category) +
              '</div><ul class="browse-list">' +
              g.items
                .map(function (it) {
                  return (
                    '<li><a class="wikilink" href="' +
                    it.slug +
                    '.html" data-wiki-slug="' +
                    it.slug +
                    '">' +
                    escapeHtml(it.title) +
                    "</a></li>"
                  );
                })
                .join("") +
              "</ul></div>"
            );
          })
          .join("") +
        "</div>";
    }
    var navboxMount = document.getElementById("wiki-navbox-mount");
    if (navboxMount) {
      navboxMount.innerHTML =
        '<nav class="navbox" aria-label="Wiki directory"><div class="navbox-title"><a href="index.html">Laminate Physics Wiki</a></div><table><tbody>' +
        navGroups
          .map(function (g) {
            return (
              '<tr><th scope="row">' +
              escapeHtml(g.category) +
              '</th><td class="navbox-items">' +
              g.items
                .map(function (it) {
                  return (
                    '<span><a class="wikilink" href="' +
                    it.slug +
                    '.html" data-wiki-slug="' +
                    it.slug +
                    '">' +
                    escapeHtml(it.title) +
                    "</a></span>"
                  );
                })
                .join("") +
              "</td></tr>"
            );
          })
          .join("") +
        "</tbody></table></nav>";
    }
  }

  // 3. Instant search (/ or Cmd+K)
  var input = document.getElementById("wiki-search");
  var resultsEl = document.getElementById("wiki-search-results");
  var activeIdx = -1;
  var currentMatches = [];

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderSearch(query) {
    if (!resultsEl) return;
    var q = query.trim().toLowerCase();
    if (!q) {
      resultsEl.classList.remove("open");
      resultsEl.innerHTML = "";
      currentMatches = [];
      activeIdx = -1;
      return;
    }
    loadIndex(function (data) {
      var pages = Object.values(data);
      currentMatches = pages
        .map(function (p) {
          var t = p.title.toLowerCase();
          var s = p.summary.toLowerCase();
          var c = p.category.toLowerCase();
          var a = (p.aliases || []).join(" ").toLowerCase();
          var score = 0;
          if (t === q) score += 100;
          else if (t.startsWith(q)) score += 60;
          else if (t.includes(q)) score += 40;
          if (a.includes(q)) score += 30;
          if (c.includes(q)) score += 15;
          if (s.includes(q)) score += 10;
          return { page: p, score: score };
        })
        .filter(function (m) { return m.score > 0; })
        .sort(function (a, b) { return b.score - a.score || a.page.title.localeCompare(b.page.title); })
        .slice(0, 8);

      activeIdx = currentMatches.length ? 0 : -1;
      if (!currentMatches.length) {
        resultsEl.innerHTML = '<div class="wiki-search-item"><div class="wiki-search-desc">No matching articles.</div></div>';
      } else {
        resultsEl.innerHTML = currentMatches
          .map(function (m, idx) {
            var p = m.page;
            return (
              '<a class="wiki-search-item' + (idx === 0 ? " active" : "") + '" href="' + p.slug + '.html">' +
              '<span class="wiki-search-title">' + escapeHtml(p.title) + "</span>" +
              '<span class="wiki-search-cat">' + escapeHtml(p.category) + "</span>" +
              '<div class="wiki-search-desc">' + escapeHtml(p.summary) + "</div>" +
              "</a>"
            );
          })
          .join("");
      }
      resultsEl.classList.add("open");
    });
  }

  if (input) {
    input.addEventListener("input", function () { renderSearch(input.value); });
    input.addEventListener("focus", function () { if (input.value.trim()) renderSearch(input.value); });
    input.addEventListener("keydown", function (e) {
      if (!resultsEl || !resultsEl.classList.contains("open")) return;
      var items = resultsEl.querySelectorAll("a.wiki-search-item");
      if (!items.length) return;
      if (e.key === "ArrowDown") {
        e.preventDefault();
        activeIdx = (activeIdx + 1) % items.length;
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        activeIdx = (activeIdx - 1 + items.length) % items.length;
      } else if (e.key === "Enter" && activeIdx >= 0) {
        e.preventDefault();
        window.location.href = items[activeIdx].getAttribute("href");
        return;
      } else if (e.key === "Escape") {
        resultsEl.classList.remove("open");
        input.blur();
        return;
      }
      items.forEach(function (el, idx) {
        el.classList.toggle("active", idx === activeIdx);
      });
    });
    document.addEventListener("click", function (e) {
      if (resultsEl && !resultsEl.contains(e.target) && e.target !== input) {
        resultsEl.classList.remove("open");
      }
    });
  }

  document.addEventListener("keydown", function (e) {
    if (!input) return;
    var tag = document.activeElement ? document.activeElement.tagName : "";
    var typing = tag === "INPUT" || tag === "TEXTAREA";
    if ((e.key === "/" && !typing) || ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k")) {
      e.preventDefault();
      input.focus();
      input.select();
    }
  });

  // 4. Wikipedia-style Hover Page Previews
  var card = document.createElement("div");
  card.className = "wiki-preview-card";
  card.setAttribute("role", "tooltip");
  document.body.appendChild(card);

  var hoverTimer = null;
  function hidePreview() {
    clearTimeout(hoverTimer);
    card.classList.remove("visible");
  }

  document.querySelectorAll("a.wikilink[data-wiki-slug]").forEach(function (link) {
    link.addEventListener("mouseenter", function () {
      var slug = link.getAttribute("data-wiki-slug");
      hoverTimer = setTimeout(function () {
        loadIndex(function (data) {
          var p = data[slug];
          if (!p) return;
          var factsHtml = "";
          if (p.facts && p.facts.length) {
            factsHtml =
              '<div class="wiki-preview-facts">' +
              p.facts
                .slice(0, 3)
                .map(function (f) {
                  return "<div><strong>" + escapeHtml(f.label) + ":</strong> " + escapeHtml(f.value) + "</div>";
                })
                .join("") +
              "</div>";
          }
          card.innerHTML =
            '<div class="wiki-preview-cat">' + escapeHtml(p.category) + "</div>" +
            '<div class="wiki-preview-title">' + escapeHtml(p.title) + "</div>" +
            '<p class="wiki-preview-summary">' + escapeHtml(p.summary) + "</p>" +
            factsHtml;

          var rect = link.getBoundingClientRect();
          var cardW = 320;
          var left = Math.min(window.innerWidth - cardW - 14, Math.max(14, rect.left));
          var top = rect.bottom + 8;
          if (top + 180 > window.innerHeight && rect.top > 200) {
            top = Math.max(14, rect.top - 170);
          }
          card.style.left = left + "px";
          card.style.top = top + "px";
          card.classList.add("visible");
        });
      }, 210);
    });
    link.addEventListener("mouseleave", hidePreview);
    link.addEventListener("click", hidePreview);
  });
  window.addEventListener("scroll", hidePreview, { passive: true });

  // 5. Scroll-spy active TOC highlight
  var tocLinks = Array.from(document.querySelectorAll(".toc-list a"));
  if (tocLinks.length && "IntersectionObserver" in window) {
    var headings = tocLinks
      .map(function (a) {
        var id = a.getAttribute("href").slice(1);
        return { a: a, el: document.getElementById(id) };
      })
      .filter(function (x) { return x.el; });

    var observer = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            tocLinks.forEach(function (a) { a.classList.remove("active"); });
            var match = headings.find(function (h) { return h.el === entry.target; });
            if (match) match.a.classList.add("active");
          }
        });
      },
      { rootMargin: "-64px 0px -70% 0px", threshold: 0 }
    );
    headings.forEach(function (h) { observer.observe(h.el); });
  }
})();
"#;
