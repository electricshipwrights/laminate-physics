//! Generates the 3D Results index (`results.html`) and one dedicated Wikipedia-style
//! interactive WebGL2 page per simulation case (`result-<id>.html`) from
//! `docs/results-data/manifest.json`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::markdown::{Article, escape_html};
use crate::render::{PreviewEntry, PreviewFact};

#[derive(Debug, Clone, Deserialize)]
pub struct ResultsManifest {
    pub version: u32,
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub bricks: BTreeMap<String, BrickInfo>,
    #[serde(default)]
    pub cases: Vec<ResultCase>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BrickInfo {
    pub name: String,
    pub bytes_gz: u64,
    pub dims: Vec<u32>,
    pub spacing_mm: f64,
    #[serde(default)]
    pub active_blocks: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CaseMetric {
    pub label: String,
    pub value: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CaseTableRow {
    pub geometry: String,
    pub regime: String,
    pub key_result: String,
    pub grid: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResultCase {
    pub id: String,
    pub title: String,
    pub short_title: String,
    pub category: String,
    pub category_label: String,
    pub solver: String,
    pub kind: String,
    pub brick_id: String,
    pub bytes_gz: u64,
    pub solve_wall_s: f64,
    #[serde(default)]
    pub opt_wall_s: Option<f64>,
    #[serde(default)]
    pub sim_duration_s: f64,
    pub summary: String,
    pub repro_command: String,
    #[serde(default)]
    pub metrics: Vec<CaseMetric>,
    pub table_row: CaseTableRow,
    #[serde(default)]
    pub compare_with: Option<String>,
    #[serde(default)]
    pub compare_label: Option<String>,
    #[serde(default)]
    pub runtime_note: Option<String>,
}

pub fn load_results_manifest(repo_root: &Path) -> Result<Option<ResultsManifest>, String> {
    let path = repo_root.join("docs/results-data/manifest.json");
    if !path.is_file() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let m: ResultsManifest =
        serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
    Ok(Some(m))
}

pub fn fmt_solve_time(sec: f64) -> String {
    if !sec.is_finite() || sec <= 0.0 {
        "—".to_string()
    } else if sec < 1.0 {
        format!("{} ms", (sec * 1000.0).round() as u64)
    } else if sec < 10.0 {
        format!("{sec:.2} s")
    } else {
        format!("{sec:.1} s")
    }
}

pub fn fmt_kb(bytes: u64) -> String {
    if bytes < 1024 * 1024 {
        format!("{} KB", (bytes + 512) / 1024)
    } else {
        format!("{:.2} MB", (bytes as f64) / (1024.0 * 1024.0))
    }
}

fn vessel_group(c: &ResultCase) -> &'static str {
    if c.id.starts_with("nootka-") {
        "Nootka Princess (13.1 m, 20 t Cruiser)"
    } else if c.id.starts_with("larry-") {
        "Larry (7.25 m Bridgedeck Catamaran & T-Foils)"
    } else {
        "VP1304 Propeller & Rudder"
    }
}

fn related_wiki_links(c: &ResultCase) -> Vec<(&'static str, &'static str)> {
    let mut links = Vec::new();
    if c.solver.contains("hullwave") || c.category == "hullwave" {
        links.push(("hullwave", "HullWave"));
    }
    if c.solver.contains("seakeeping") || c.id.contains("seakeeping") || c.id.contains("vof") {
        links.push(("seakeeping", "6-DOF Seakeeping"));
    }
    if c.solver.contains("interfoam") || c.id.contains("rudder-cfd") {
        links.push(("interfoam", "InterFoam VOF"));
    }
    if c.id.contains("prop") || c.solver.contains("prop") || c.solver.contains("self-prop") {
        links.push(("propulsion", "Propellers & Self-Propulsion"));
    }
    if c.id.contains("vp1304") {
        links.push(("jbc-vp1304", "JBC & PPTC VP1304"));
    }
    if c.title.contains("@grad") || c.opt_wall_s.is_some() {
        links.push(("reverse-mode-grad", "Reverse-mode @grad"));
    }
    links.push(("sdf-brick", "SDFBrick"));
    links
}

/// Register all 15 individual 3D result pages into the wiki search & hover-preview index.
pub fn register_result_previews(
    manifest: &ResultsManifest,
    preview_map: &mut BTreeMap<String, PreviewEntry>,
) {
    for c in &manifest.cases {
        let slug = format!("result-{}", c.id);
        let mut facts = vec![
            PreviewFact {
                label: "Geometry".to_string(),
                value: c.table_row.geometry.clone(),
            },
            PreviewFact {
                label: "Regime".to_string(),
                value: c.table_row.regime.clone(),
            },
            PreviewFact {
                label: "Key result".to_string(),
                value: c.table_row.key_result.clone(),
            },
        ];
        if let Some(opt) = c.opt_wall_s.filter(|&x| x > 0.0) {
            facts[2] = PreviewFact {
                label: "Runtime".to_string(),
                value: format!("{} opt · {} sim", fmt_solve_time(opt), fmt_solve_time(c.solve_wall_s)),
            };
        }
        preview_map.insert(
            slug.clone(),
            PreviewEntry {
                slug,
                title: c.short_title.clone(),
                category: format!("3D Results · {}", c.category_label),
                summary: c.summary.clone(),
                aliases: vec![c.id.clone(), c.title.clone(), c.solver.clone()],
                facts,
            },
        );
    }
}

/// Render `results.html` (index of all 15 precomputed 3D simulations) and one
/// dedicated interactive `result-<id>.html` page for each simulation.
pub fn render_result_pages(
    manifest: &ResultsManifest,
    categories: &[(String, Vec<&Article>)],
    files: &mut BTreeMap<String, String>,
) {
    let by_id: BTreeMap<&str, &ResultCase> = manifest
        .cases
        .iter()
        .map(|c| (c.id.as_str(), c))
        .collect();

    files.insert(
        "results.html".to_string(),
        render_results_index(manifest, &by_id, categories),
    );

    for c in &manifest.cases {
        files.insert(
            format!("result-{}.html", c.id),
            render_single_result_page(c, manifest, &by_id, categories),
        );
    }
}

fn render_results_index(
    manifest: &ResultsManifest,
    by_id: &BTreeMap<&str, &ResultCase>,
    categories: &[(String, Vec<&Article>)],
) -> String {
    let groups = [
        ("nootka", "Nootka Princess (13.1 m, 20 t Cruiser)"),
        ("larry", "Larry (7.25 m Bridgedeck Catamaran & T-Foils)"),
        ("vp1304", "VP1304 Propeller & Rudder"),
    ];

    let mut tables_html = String::new();
    for (anchor, group_title) in groups {
        let matching: Vec<&ResultCase> = manifest
            .cases
            .iter()
            .filter(|c| vessel_group(c) == group_title)
            .collect();
        if matching.is_empty() {
            continue;
        }
        tables_html.push_str(&format!(
            "<h2 id=\"{anchor}\">{} <a class=\"anchor-link\" href=\"#{anchor}\" aria-label=\"Link to section\">#</a></h2>\n",
            escape_html(group_title)
        ));
        tables_html.push_str(
            "<div class=\"table-scroll\"><table class=\"wikitable\">\n<thead><tr>\
            <th>Simulation</th><th>Solver</th><th>Regime</th><th>Key result</th>\
            <th class=\"num\">Solve time</th><th class=\"num\">Size (gz)</th><th>Compare</th>\
            </tr></thead>\n<tbody>\n",
        );
        for c in matching {
            let slug = format!("result-{}", c.id);
            let brick_gz = manifest.bricks.get(&c.brick_id).map(|b| b.bytes_gz).unwrap_or(0);
            let total_gz = fmt_kb(brick_gz + c.bytes_gz);
            let solve_str = match c.opt_wall_s.filter(|&x| x > 0.0) {
                Some(opt) => format!("{} opt · {}", fmt_solve_time(opt), fmt_solve_time(c.solve_wall_s)),
                None => fmt_solve_time(c.solve_wall_s),
            };
            let cmp_html = match c.compare_with.as_deref().and_then(|id| by_id.get(id)) {
                Some(partner) => format!(
                    "<a href=\"{slug}.html?split=1\">Side-by-side</a> vs <a class=\"wikilink\" href=\"result-{}.html\" data-wiki-slug=\"result-{}\">{}</a>",
                    escape_html(&partner.id),
                    escape_html(&partner.id),
                    escape_html(&partner.short_title),
                ),
                None => "—".to_string(),
            };
            tables_html.push_str(&format!(
                "<tr><td><strong><a class=\"wikilink\" href=\"{slug}.html\" data-wiki-slug=\"{slug}\">{}</a></strong><div class=\"res-sub\">{}</div></td>\
                <td><code>{}</code></td><td>{}</td><td>{}</td>\
                <td class=\"num\">{}</td><td class=\"num\">{}</td><td>{cmp_html}</td></tr>\n",
                escape_html(&c.short_title),
                escape_html(&c.title),
                escape_html(&c.solver),
                escape_html(&c.table_row.regime),
                escape_html(&c.table_row.key_result),
                escape_html(&solve_str),
                escape_html(&total_gz),
            ));
        }
        tables_html.push_str("</tbody></table></div>\n");
    }

    let browse_html = render_topics_sidebar(categories, None, Some(manifest), None);
    let navbox_html = render_full_navbox(categories, manifest, None);

    format!(
        r##"<!DOCTYPE html>
<!-- Generated by lam-docs from docs/results-data/manifest.json. Do not edit by hand. -->
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Interactive 3D Results — Laminate Physics Wiki</title>
<meta name="description" content="Directory of {count} interactive WebGL2 3D raymarched Laminate Physics simulations across HullWave, hydrofoils, propellers, and two-phase VOF CFD.">
<link rel="stylesheet" href="wiki.css">
<style>
  .res-sub {{ font-size: 12px; color: var(--ink-muted); margin-top: 2px; }}
</style>
<script>
// Backwards-compatible redirect for legacy results.html?case=<id> or #id links
(function () {{
  var p = new URLSearchParams(location.search);
  var id = p.get("case") || location.hash.replace(/^#/, "");
  if (id && /^[a-z0-9-]+$/.test(id) && id !== "nootka" && id !== "larry" && id !== "vp1304" && id !== "how-it-works") {{
    var qs = p.get("split") === "1" ? "?split=1" : "";
    location.replace("result-" + id + ".html" + qs);
  }}
}})();
</script>
</head>
<body>

{header}

<div class="wiki-shell">
  <aside class="wiki-sidebar" aria-label="Navigation">
    <div class="sidebar-section">
      <div class="sidebar-heading">Contents</div>
      <ul class="toc-list">
        <li class="toc-l2"><a href="#nootka">Nootka Princess (20 t)</a></li>
        <li class="toc-l2"><a href="#larry">Larry Catamaran &amp; T-Foils</a></li>
        <li class="toc-l2"><a href="#vp1304">VP1304 Prop &amp; Rudder</a></li>
        <li class="toc-l2"><a href="#how-it-works">How the viewer works</a></li>
      </ul>
    </div>
    {browse_html}
  </aside>

  <main class="wiki-article wide">
    <div class="article-header">
      <h1>Interactive 3D results</h1>
    </div>
    <p class="site-sub">From Laminate Physics Wiki &middot; {count} Precomputed WebGL2 Simulations</p>

    <div class="article-body">
      <aside class="infobox" aria-label="3D Results summary">
        <div class="infobox-title">Interactive 3D Results</div>
        <div class="infobox-sub">WebGL2 Two-Level SDF Raymarcher</div>
        <table><tbody>
          <tr><th scope="row">Simulations</th><td>{count} dedicated pages</td></tr>
          <tr><th scope="row">Vessels</th><td>Nootka Princess (20 t), Larry (2 t cat), VP1304</td></tr>
          <tr><th scope="row">Geometry</th><td>Format-v2 <a class="wikilink" href="sdf-brick.html" data-wiki-slug="sdf-brick">SDFBrick</a></td></tr>
          <tr><th scope="row">Backend</th><td>{backend}</td></tr>
          <tr><th scope="row">Renderer</th><td>Shared with <a class="wikilink" href="visualization.html" data-wiki-slug="visualization"><code>lamx serve</code></a></td></tr>
          <tr><th scope="row">Manifest</th><td><a href="results-data/manifest.json"><code>manifest.json</code></a></td></tr>
        </tbody></table>
      </aside>

      <p>Each precomputed simulation below has its own dedicated interactive 3D page rendered live in your browser from gzipped Format-v2 <a class="wikilink" href="sdf-brick.html" data-wiki-slug="sdf-brick">SDFBrick</a> and <code>laminate_6dof_trace_v1</code> files produced by <a class="wikilink" href="lamx.html" data-wiki-slug="lamx"><code>lamx</code></a>. Click any simulation title to orbit, scrub time or speed, inspect SDF cutaway planes, and toggle live side-by-side A/B comparisons.</p>

      {tables_html}

      <h2 id="how-it-works">How the viewer works <a class="anchor-link" href="#how-it-works" aria-label="Link to section">#</a></h2>
      <p>Every simulation page runs the same GLSL ES 3.00 two-level SDF + 6-DOF free-surface raymarcher used by <a class="wikilink" href="visualization.html" data-wiki-slug="visualization"><code>lamx serve</code></a> (source in <code>web/sdf-raymarch/src/</code>, copied into <code>docs/viewer/</code>). Sparse 8<sup>3</sup> fine SDF blocks and coarse grids unpack directly into <code>R32F</code> / <code>R32I</code> WebGL2 textures and sphere-trace analytically on your GPU.</p>
      <p>Time-stepped CFD runs are packed with <code>//crates/lam-devtools:pack_trace</code> into a contiguous float32 wave buffer (<code>.waves.bin.gz</code>) decompressed in the browser via <code>DecompressionStream('gzip')</code>, interpolating 6-DOF poses with quaternion SLERP at 60 fps.</p>
    </div>

    {navbox_html}

    <div class="catlinks">
      <strong>Category:</strong> 3D Results &middot;
      <strong>Data manifest:</strong> <a href="results-data/manifest.json"><code>docs/results-data/manifest.json</code></a>
    </div>
    <footer class="wiki-footer">
      Generated from <code>docs/results-data/manifest.json</code> via <code>bazel run //crates/lam-docs:lam_docs_bin -- build</code>.
    </footer>
  </main>
</div>

<script src="wiki.js"></script>
</body>
</html>
"##,
        count = manifest.cases.len(),
        backend = escape_html(&manifest.backend),
        header = render_header(true),
    )
}

fn render_single_result_page(
    c: &ResultCase,
    manifest: &ResultsManifest,
    by_id: &BTreeMap<&str, &ResultCase>,
    categories: &[(String, Vec<&Article>)],
) -> String {
    let brick = manifest.bricks.get(&c.brick_id);
    let total_gz = fmt_kb(brick.map(|b| b.bytes_gz).unwrap_or(0) + c.bytes_gz);
    let solve_str = match c.opt_wall_s.filter(|&x| x > 0.0) {
        Some(opt) => format!("{} opt · {} sim", fmt_solve_time(opt), fmt_solve_time(c.solve_wall_s)),
        None => fmt_solve_time(c.solve_wall_s),
    };
    let partner_row = match c.compare_with.as_deref().and_then(|id| by_id.get(id)) {
        Some(p) => format!(
            "<tr><th scope=\"row\">Paired A/B</th><td><a class=\"wikilink\" href=\"result-{0}.html\" data-wiki-slug=\"result-{0}\">{1}</a> (<a href=\"result-{2}.html?split=1\">side-by-side</a>)</td></tr>\n",
            escape_html(&p.id),
            escape_html(&p.short_title),
            escape_html(&c.id),
        ),
        None => String::new(),
    };
    let related_html = related_wiki_links(c)
        .into_iter()
        .map(|(slug, label)| {
            format!(
                "<a class=\"wikilink\" href=\"{slug}.html\" data-wiki-slug=\"{slug}\">{label}</a>"
            )
        })
        .collect::<Vec<_>>()
        .join(" &middot; ");

    // Pre-render static metrics table rows (live JS also preserves/refreshes them)
    let mut metrics_rows = String::new();
    for m in &c.metrics {
        metrics_rows.push_str(&format!(
            "<tr><th scope=\"row\">{}</th><td>{}</td></tr>\n",
            escape_html(&m.label),
            escape_html(&m.value)
        ));
    }
    if let Some(b) = brick {
        let dims = b
            .dims
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("×");
        metrics_rows.push_str(&format!(
            "<tr><th scope=\"row\">SDF brick / trace</th><td>{dims} (h = {} mm, {} gz) · trace {} gz</td></tr>\n",
            b.spacing_mm,
            fmt_kb(b.bytes_gz),
            fmt_kb(c.bytes_gz),
        ));
    }

    let browse_html = render_topics_sidebar(categories, None, Some(manifest), Some(&c.id));
    let navbox_html = render_full_navbox(categories, manifest, Some(&c.id));
    let locked_id_json = serde_json::to_string(&c.id).unwrap_or_else(|_| "\"\"".to_string());

    format!(
        r##"<!DOCTYPE html>
<!-- Generated by lam-docs from docs/results-data/manifest.json. Do not edit by hand. -->
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{short_title} — 3D Results — Laminate Physics Wiki</title>
<meta name="description" content="{summary}">
<link rel="stylesheet" href="wiki.css">
<style>{viewer_css}</style>
</head>
<body>

{header}

<div class="wiki-shell">
  <aside class="wiki-sidebar" aria-label="Navigation">
    <div class="sidebar-section">
      <div class="sidebar-heading">Contents</div>
      <ul class="toc-list">
        <li class="toc-l2"><a href="#viewerSection">Interactive 3D viewport</a></li>
        <li class="toc-l2"><a href="#metrics">Simulation metrics</a></li>
        <li class="toc-l2"><a href="#reproduce">Reproduce locally</a></li>
      </ul>
    </div>
    {browse_html}
  </aside>

  <main class="wiki-article wide">
    <div class="article-header">
      <h1>{title}</h1>
    </div>
    <p class="site-sub">From Laminate Physics Wiki &middot; <a href="results.html">3D Results</a> &middot; {category_label}</p>

    <div class="article-body">
      <aside class="infobox" aria-label="Simulation summary">
        <div class="infobox-title">{short_title}</div>
        <div class="infobox-sub">{category_label} &middot; {kind_label}</div>
        <table><tbody>
          <tr><th scope="row">Solver</th><td><code>{solver}</code></td></tr>
          <tr><th scope="row">Geometry</th><td>{geometry}</td></tr>
          <tr><th scope="row">Regime</th><td>{regime}</td></tr>
          <tr><th scope="row">Key result</th><td>{key_result}</td></tr>
          <tr><th scope="row">Grid / Tank</th><td>{grid}</td></tr>
          <tr><th scope="row">Solve time</th><td>{solve_str}</td></tr>
          <tr><th scope="row">Data size</th><td>{total_gz}</td></tr>
          {partner_row}<tr><th scope="row">Related</th><td>{related_html}</td></tr>
        </tbody></table>
      </aside>

      <p id="caseSummary">{summary}</p>
      <p>Part of the <a href="results.html">Interactive 3D Results</a> directory. Drag the viewport to orbit, scroll to zoom, or use the controls on the right to inspect SDF cutaway contours, cut-cell voxels, and camera presets.</p>

      <h2 id="viewerSection">Interactive 3D viewport <a class="anchor-link" href="#viewerSection" aria-label="Link to section">#</a></h2>

      <div class="viewer-grid">
        <div class="stage-shell">
          <div class="runtime-bar" aria-live="polite">
            <div class="runtime-primary">
              <span class="runtime-group" id="runtimeOptGroup" hidden>
                <span class="runtime-label" id="runtimeOptLabel">@grad opt</span>
                <span class="runtime-value" id="runtimeOptValue">&mdash;</span>
              </span>
              <span class="runtime-sep" id="runtimeSep" hidden>&middot;</span>
              <span class="runtime-group">
                <span class="runtime-label" id="runtimeSimLabel">Simulation runtime</span>
                <span class="runtime-value" id="runtimeValue">{solve_str}</span>
              </span>
              <span class="runtime-meta" id="runtimeMeta"></span>
            </div>
            <div class="compare-actions">
              <span id="gpuBadge" class="badge b-cpu">WebGL2</span>
              <button id="splitBtn" class="split-btn" type="button" hidden aria-pressed="false">Side-by-side</button>
              <button id="compareBtn" class="compare-btn" type="button" hidden></button>
            </div>
          </div>

          <div class="canvas-stage" id="canvasStage">
            <div class="stage-pane" id="stagePaneA">
              <canvas id="glCanvas"></canvas>
              <div class="pane-label" id="paneLabelA" hidden>&mdash;</div>
              <div class="stage-badge-top" id="sceneTag">&mdash;</div>
              <div class="stage-hud" id="hudText">Initializing WebGL2&hellip;</div>
            </div>
            <div class="stage-pane" id="stagePaneB" hidden>
              <canvas id="glCanvasB"></canvas>
              <div class="pane-label" id="paneLabelB">&mdash;</div>
              <div class="stage-badge-top" id="sceneTagB">&mdash;</div>
              <div class="stage-hud" id="hudTextB">&mdash;</div>
            </div>
            <div class="loading-overlay" id="loadingOverlay">
              <span id="loadingLabel">Loading {short_title}&hellip;</span>
            </div>
            <div class="error-banner" id="errorBanner" hidden></div>
          </div>

          <div class="timeline-panel">
            <div class="timeline-row" id="speedControls" hidden>
              <button id="steadyMotionBtn" class="sm-btn primary" type="button" title="Pause or resume buoy/shoreline motion (Space)">Pause</button>
              <strong style="font-size: 12.5px; white-space: nowrap;">Speed</strong>
              <input id="wakeSpeedSlider" class="scrub" type="range" min="3.0" max="8.0" step="0.1" value="7.0" aria-label="Vessel speed (m/s)">
              <span id="wakeSpeedVal" class="ctrl-val" style="min-width: 60px; font-weight: 700; color: var(--ink);">7.0 m/s</span>
              <button type="button" class="sm-btn" data-wake-speed="3.0">3 m/s</button>
              <button type="button" class="sm-btn" data-wake-speed="5.0">5 m/s</button>
              <button type="button" class="sm-btn" data-wake-speed="7.0">7 m/s</button>
            </div>

            <div class="timeline-row" id="playbackControls" hidden>
              <button id="playBtn" class="sm-btn primary" type="button">Pause</button>
              <button id="stepBackBtn" class="sm-btn" type="button" title="Previous frame (Left Arrow)">Prev</button>
              <button id="stepFwdBtn" class="sm-btn" type="button" title="Next frame (Right Arrow)">Next</button>
              <select id="speedSelect" class="sm-btn" title="Playback speed">
                <option value="0.25">0.25&times;</option>
                <option value="0.5">0.5&times;</option>
                <option value="1" selected>1.0&times;</option>
                <option value="2">2.0&times;</option>
              </select>
              <label class="chk-inline"><input id="interpChk" type="checkbox" checked> Smooth 60fps</label>
              <input id="timeSlider" class="scrub" type="range" min="0" max="1" step="0.001" value="0" aria-label="Simulation time">
            </div>

            <div class="readout-row">
              <span id="timeReadout">&mdash;</span>
              <span id="dofReadout">&mdash;</span>
            </div>

            <div class="plot-wrap" id="plotWrap" hidden>
              <canvas id="plotCanvas"></canvas>
              <select id="plotSeriesSelect" class="plot-select" aria-label="Telemetry plot channel">
                <option value="forces">Forces Fx / Fz (N)</option>
                <option value="attitude">Roll / Pitch / Yaw (deg)</option>
                <option value="translation">Surge / Sway / Heave (mm)</option>
              </select>
            </div>
          </div>
        </div>

        <aside class="ctrl-rail">
          <div class="ctrl-card" id="rudderPanel" hidden>
            <h3>Rudder helm (in propwash)</h3>
            <div class="ctrl-row">
              <label for="helmSlider">Helm angle</label>
              <input id="helmSlider" type="range" min="-30" max="30" step="1" value="18">
              <span id="helmVal" class="ctrl-val">+18&deg;</span>
            </div>
            <div class="preset-grid">
              <button type="button" class="sm-btn" data-helm="-18">-18&deg; Port</button>
              <button type="button" class="sm-btn" data-helm="0">0&deg; Mid</button>
              <button type="button" class="sm-btn" data-helm="18">+18&deg; Stbd</button>
            </div>
            <p class="ctrl-note" id="rudderForceNote">3D viscous k-&omega; SST rudder forces update live with helm angle.</p>
          </div>

          <div class="ctrl-card">
            <h3>Shader &amp; display</h3>
            <div class="ctrl-row">
              <label for="modeSelect">Mode</label>
              <select id="modeSelect">
                <option value="shaded" selected>Shaded (Hull + Ocean)</option>
                <option value="cutaway">Cutaway SDF Contours</option>
                <option value="cutcell">Cut-Cell 3D DDA Voxels</option>
                <option value="zebra">Zebra Fairness</option>
                <option value="diag">Two-Level Brick Diag</option>
              </select>
            </div>
            <div class="ctrl-row">
              <label for="resSelect">Quality</label>
              <select id="resSelect">
                <option value="auto" selected>Auto (2&times; SSAA paused)</option>
                <option value="0.65">Fast (0.65&times;)</option>
                <option value="1">Native (1&times;)</option>
                <option value="2">2&times;2 SSAA</option>
              </select>
            </div>
            <div class="chk-grid">
              <label><input id="waterChk" type="checkbox" checked> Free Surface</label>
              <label><input id="fxChk" type="checkbox" checked> Wake / Flow FX</label>
              <label><input id="envChk" type="checkbox" checked> Shore &amp; Buoys</label>
              <label><input id="linesChk" type="checkbox"> Hull Lines</label>
              <label><input id="floorChk" type="checkbox"> Floor</label>
            </div>
            <div class="ctrl-row">
              <label for="waveAmpSlider">Wave scale</label>
              <input id="waveAmpSlider" type="range" min="0" max="3.5" step="0.05" value="1.0">
              <span id="waveAmpVal" class="ctrl-val">1.00&times;</span>
            </div>
          </div>

          <div class="ctrl-card" id="slicePanel" hidden>
            <h3>Slice / voxel plane</h3>
            <div class="ctrl-row">
              <label for="sliceAxisSelect">Axis</label>
              <select id="sliceAxisSelect">
                <option value="y" selected>Y (Centerplane)</option>
                <option value="x">X (Station)</option>
                <option value="z">Z (Waterplane)</option>
              </select>
            </div>
            <div class="ctrl-row">
              <label for="sliceOffSlider">Offset</label>
              <input id="sliceOffSlider" type="range" min="-1" max="1" step="0.01" value="0">
              <span id="sliceOffVal" class="ctrl-val">0.00 m</span>
            </div>
            <div class="ctrl-row" id="dxRow" hidden>
              <label for="dxSlider">Voxel dx</label>
              <input id="dxSlider" type="range" min="0.01" max="0.12" step="0.002" value="0.04">
              <span id="dxVal" class="ctrl-val">40 mm</span>
            </div>
          </div>

          <div class="ctrl-card">
            <h3>Camera</h3>
            <div class="preset-grid">
              <button class="sm-btn" data-cam="-132,24,1.65" type="button">3/4 Bow</button>
              <button class="sm-btn" data-cam="-90,14,1.55" type="button">Beam</button>
              <button class="sm-btn" data-cam="-46,20,1.65" type="button">3/4 Stern</button>
              <button class="sm-btn" data-cam="-90,82,2.05" type="button">Top Plan</button>
              <button class="sm-btn" data-cam="-126,-16,1.45" type="button">Under Keel</button>
              <button class="sm-btn" data-cam="reset" type="button">Reset</button>
            </div>
            <p class="ctrl-note">Drag to orbit &middot; Scroll to zoom &middot; Shift+drag or right-drag to pan &middot; Double-click to reset &middot; Space to play/pause.</p>
            <div style="margin-top: 8px;">
              <button id="pngBtn" class="sm-btn" type="button" style="width: 100%;">Save 2&times; SSAA PNG</button>
            </div>
          </div>
        </aside>
      </div>

      <h2 id="metrics">Simulation metrics <a class="anchor-link" href="#metrics" aria-label="Link to section">#</a></h2>
      <div class="table-scroll">
        <table class="wikitable">
          <tbody id="caseMetrics">{metrics_rows}</tbody>
        </table>
      </div>

      <h2 id="reproduce">Reproduce locally <a class="anchor-link" href="#reproduce" aria-label="Link to section">#</a></h2>
      <div class="repro-bar">
        <span>Run this simulation locally with <code>lamx</code></span>
        <button id="copyCmdBtn" class="sm-btn" type="button">Copy</button>
      </div>
      <pre><code id="reproCmd">{repro_cmd}</code></pre>
    </div>

    {navbox_html}

    <div class="catlinks">
      <strong>Category:</strong> <a href="results.html">3D Results</a> &middot; {category_label} &middot;
      <strong>Data manifest:</strong> <a href="results-data/manifest.json"><code>docs/results-data/manifest.json</code></a>
    </div>
    <footer class="wiki-footer">
      Generated from <code>docs/results-data/manifest.json</code> via <code>bazel run //crates/lam-docs:lam_docs_bin -- build</code>.
    </footer>
  </main>
</div>

<script>window.__LOCKED_CASE_ID__ = {locked_id_json};</script>
<script src="wiki.js"></script>
<script type="module" src="viewer/results_app.js?v=19"></script>
</body>
</html>
"##,
        short_title = escape_html(&c.short_title),
        title = escape_html(&c.title),
        summary = escape_html(&c.summary),
        category_label = escape_html(&c.category_label),
        kind_label = if c.kind == "transient" {
            "Animated 6-DOF"
        } else {
            "Steady"
        },
        solver = escape_html(&c.solver),
        geometry = escape_html(&c.table_row.geometry),
        regime = escape_html(&c.table_row.regime),
        key_result = escape_html(&c.table_row.key_result),
        grid = escape_html(&c.table_row.grid),
        repro_cmd = escape_html(&c.repro_command),
        header = render_header(true),
        viewer_css = VIEWER_CSS,
    )
}

fn render_header(results_active: bool) -> String {
    let active = if results_active {
        " class=\"active\" aria-current=\"page\""
    } else {
        ""
    };
    format!(
        r#"<header class="wiki-header">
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
      <a href="results.html"{active}>3D Results</a>
      <a href="scorecard.html">Scorecard</a>
      <a href="sdf-brick-explorer.html">SDF Explorer</a>
      <a class="external" href="https://github.com/electricshipwrights/laminate-physics" target="_blank" rel="noopener">GitHub</a>
      <button id="wiki-theme-toggle" class="theme-btn" type="button" aria-label="Toggle color theme">Dark</button>
    </nav>
  </div>
</header>"#
    )
}

fn render_topics_sidebar(
    categories: &[(String, Vec<&Article>)],
    current_article: Option<&str>,
    manifest: Option<&ResultsManifest>,
    current_case: Option<&str>,
) -> String {
    let mut out = String::new();
    if let Some(m) = manifest {
        out.push_str("<div class=\"sidebar-section\">\n<div class=\"sidebar-heading\"><a href=\"results.html\">3D Results</a></div>\n<ul class=\"browse-list\">");
        for c in &m.cases {
            let slug = format!("result-{}", c.id);
            if current_case == Some(c.id.as_str()) {
                out.push_str(&format!(
                    "<li><a class=\"current\" href=\"{slug}.html\" aria-current=\"page\">{}</a></li>",
                    escape_html(&c.short_title)
                ));
            } else {
                out.push_str(&format!(
                    "<li><a class=\"wikilink\" href=\"{slug}.html\" data-wiki-slug=\"{slug}\">{}</a></li>",
                    escape_html(&c.short_title)
                ));
            }
        }
        out.push_str("</ul>\n</div>\n");
    }
    out.push_str("<div class=\"sidebar-section\">\n<div class=\"sidebar-heading\">Topics</div>\n");
    for (cat, list) in categories {
        if cat == "Portal" {
            continue;
        }
        out.push_str(&format!(
            "<div class=\"browse-group\"><div class=\"browse-group-title\">{}</div><ul class=\"browse-list\">",
            escape_html(cat)
        ));
        for item in list {
            if current_article == Some(item.slug.as_str()) {
                out.push_str(&format!(
                    "<li><a class=\"current\" href=\"{}.html\" aria-current=\"page\">{}</a></li>",
                    item.slug,
                    escape_html(&item.title)
                ));
            } else {
                out.push_str(&format!(
                    "<li><a class=\"wikilink\" href=\"{}.html\" data-wiki-slug=\"{}\">{}</a></li>",
                    item.slug,
                    item.slug,
                    escape_html(&item.title)
                ));
            }
        }
        out.push_str("</ul></div>\n");
    }
    out.push_str("</div>\n");
    out
}

fn render_full_navbox(
    categories: &[(String, Vec<&Article>)],
    manifest: &ResultsManifest,
    current_case: Option<&str>,
) -> String {
    let mut out = String::from(
        "<nav class=\"navbox\" aria-label=\"Wiki directory\">\n<div class=\"navbox-title\"><a href=\"index.html\">Laminate Physics Wiki</a></div>\n<table><tbody>\n",
    );
    for (cat, list) in categories {
        if cat == "Portal" {
            continue;
        }
        out.push_str(&format!(
            "<tr><th scope=\"row\">{}</th><td class=\"navbox-items\">",
            escape_html(cat)
        ));
        for item in list {
            out.push_str(&format!(
                "<span><a class=\"wikilink\" href=\"{}.html\" data-wiki-slug=\"{}\">{}</a></span>",
                item.slug,
                item.slug,
                escape_html(&item.title)
            ));
        }
        out.push_str("</td></tr>\n");
    }
    out.push_str("<tr><th scope=\"row\"><a href=\"results.html\">3D Results</a></th><td class=\"navbox-items\">");
    for c in &manifest.cases {
        let slug = format!("result-{}", c.id);
        if current_case == Some(c.id.as_str()) {
            out.push_str(&format!(
                "<span><strong>{}</strong></span>",
                escape_html(&c.short_title)
            ));
        } else {
            out.push_str(&format!(
                "<span><a class=\"wikilink\" href=\"{slug}.html\" data-wiki-slug=\"{slug}\">{}</a></span>",
                escape_html(&c.short_title)
            ));
        }
    }
    out.push_str("</td></tr>\n</tbody></table>\n</nav>\n");
    out
}

const VIEWER_CSS: &str = r#"
  .badge {
    display: inline-block;
    font: 600 11px/1.2 var(--mono);
    padding: 2px 6px;
    border-radius: 2px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--ink-muted);
  }
  .viewer-grid {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 260px;
    gap: 14px;
    align-items: start;
    clear: both;
    margin-top: 8px;
  }
  @media (max-width: 1080px) {
    .viewer-grid { grid-template-columns: minmax(0, 1fr); }
  }
  .stage-shell {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 2px;
    overflow: hidden;
  }
  .runtime-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px 14px;
    padding: 8px 12px;
    background: var(--bg-subtle);
    border-bottom: 1px solid var(--border);
  }
  .runtime-primary {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: 6px 10px;
  }
  .runtime-label {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ink-muted);
  }
  .runtime-value {
    font: 700 15px/1.15 var(--mono);
    color: var(--ink);
  }
  .runtime-group { display: inline-flex; align-items: baseline; gap: 6px; }
  .runtime-group[hidden] { display: none; }
  .runtime-sep { color: var(--border); font: 400 14px/1 var(--mono); }
  .runtime-sep[hidden] { display: none; }
  .runtime-meta { font: 12px/1.3 var(--mono); color: var(--ink-muted); }
  .compare-actions { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 6px; }
  .compare-btn, .split-btn {
    font: 600 12px/1.2 var(--sans);
    padding: 4px 9px;
    border-radius: 2px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--ink);
    cursor: pointer;
    white-space: nowrap;
  }
  .compare-btn { border-color: var(--link); background: var(--accent-soft); color: var(--link); }
  .compare-btn:hover, .split-btn:hover { border-color: var(--link); color: var(--link); }
  .split-btn[aria-pressed="true"] { border-color: var(--link); background: var(--accent-soft); color: var(--link); }
  .compare-btn[hidden], .split-btn[hidden] { display: none; }
  .canvas-stage {
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 10;
    min-height: 320px;
    background: #0d1624;
    cursor: grab;
    touch-action: none;
    user-select: none;
    display: grid;
    grid-template-columns: minmax(0, 1fr);
  }
  .canvas-stage.split-mode {
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 2px;
    background: var(--border);
    aspect-ratio: 16 / 8.5;
  }
  @media (max-width: 720px) {
    .canvas-stage.split-mode { grid-template-columns: minmax(0, 1fr); aspect-ratio: auto; }
    .canvas-stage.split-mode .stage-pane { aspect-ratio: 16 / 10; }
  }
  .canvas-stage:active { cursor: grabbing; }
  .stage-pane { position: relative; width: 100%; height: 100%; min-height: 240px; background: #0d1624; overflow: hidden; }
  .stage-pane[hidden] { display: none; }
  .stage-pane canvas { display: block; width: 100%; height: 100%; }
  .pane-label {
    position: absolute; left: 10px; top: 8px; padding: 3px 8px; border-radius: 2px;
    background: rgba(10, 15, 24, 0.8); color: #f8fafc; font: 600 11.5px/1.3 var(--sans); pointer-events: none;
  }
  .pane-label[hidden] { display: none; }
  .stage-hud {
    position: absolute; left: 10px; bottom: 8px; padding: 3px 8px; border-radius: 2px;
    background: rgba(10, 15, 24, 0.74); color: #e2e8f0; font: 11.5px/1.3 var(--mono); pointer-events: none;
  }
  .stage-badge-top {
    position: absolute; right: 10px; top: 8px; padding: 3px 8px; border-radius: 2px;
    background: rgba(10, 15, 24, 0.74); color: #cbd5e1; font: 11.5px/1.3 var(--mono); pointer-events: none;
  }
  .loading-overlay {
    position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
    background: rgba(10, 15, 24, 0.72); color: #f1f5f9; font: 13px/1.4 var(--mono); padding: 16px; text-align: center;
  }
  .loading-overlay[hidden] { display: none; }
  .error-banner {
    position: absolute; left: 12px; right: 12px; top: 12px; padding: 9px 12px; border-radius: 2px;
    background: var(--bad-bg); color: var(--bad-fg); border: 1px solid var(--bad-bd); font-size: 13px;
  }
  .error-banner[hidden] { display: none; }
  .timeline-panel { padding: 9px 12px; border-top: 1px solid var(--border); display: flex; flex-direction: column; gap: 8px; background: var(--bg); }
  .timeline-row { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; }
  .timeline-row[hidden] { display: none; }
  .scrub { flex: 1 1 150px; accent-color: var(--link); }
  .readout-row { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 6px 14px; font: 12px/1.35 var(--mono); color: var(--ink-muted); }
  .plot-wrap { position: relative; height: 76px; border: 1px solid var(--border); border-radius: 2px; overflow: hidden; }
  .plot-wrap[hidden] { display: none; }
  .plot-wrap canvas { display: block; width: 100%; height: 100%; cursor: ew-resize; }
  .plot-select {
    position: absolute; right: 6px; top: 4px; font: 11px/1.2 var(--sans); padding: 2px 5px;
    border-radius: 2px; border: 1px solid var(--border); background: var(--bg); color: var(--ink);
  }
  .ctrl-rail { display: flex; flex-direction: column; gap: 10px; }
  .ctrl-card { background: var(--bg-subtle); border: 1px solid var(--border); border-radius: 2px; padding: 10px 12px; }
  .ctrl-card h3 {
    font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
    color: var(--ink-muted); border-bottom: 1px solid var(--border-subtle); padding-bottom: 4px; margin: 0 0 8px;
  }
  .ctrl-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 7px; font-size: 12.5px; }
  .ctrl-row:last-child { margin-bottom: 0; }
  .ctrl-row label { color: var(--ink-muted); white-space: nowrap; }
  .ctrl-row select {
    flex: 1 1 auto; min-width: 0; font: 12.5px/1.2 var(--sans); padding: 4px 6px;
    border-radius: 2px; border: 1px solid var(--border); background: var(--bg); color: var(--ink);
  }
  .ctrl-row input[type="range"] { flex: 1 1 auto; min-width: 0; accent-color: var(--link); }
  .ctrl-val { font: 11.5px/1 var(--mono); color: var(--ink-muted); min-width: 46px; text-align: right; }
  .chk-grid { display: flex; flex-wrap: wrap; gap: 6px 12px; margin: 6px 0 8px; font-size: 12.5px; }
  .chk-grid label, .chk-inline { display: inline-flex; align-items: center; gap: 5px; cursor: pointer; color: var(--ink); font-size: 12.5px; }
  .preset-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 5px; }
  .sm-btn {
    font: 600 11.5px/1.2 var(--sans); padding: 5px 7px; border-radius: 2px;
    border: 1px solid var(--border); background: var(--bg); color: var(--ink); cursor: pointer;
  }
  .sm-btn:hover { border-color: var(--link); color: var(--link); }
  .sm-btn.primary { background: var(--accent-soft); border-color: var(--link); color: var(--link); }
  .ctrl-note { font-size: 11.5px; color: var(--ink-muted); margin: 7px 0 0; line-height: 1.45; }
  .repro-bar { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin: 8px 0 5px; }
  .repro-bar span { font-size: 12.5px; color: var(--ink-muted); }
"#;
