#!/usr/bin/env python3
"""
Showcase sections 13-15 for `docs/index.html`: interactive demos for the corpora that had no
canvas of their own (`lam_hydro`, `lam_froude`) and for the switchable Vreman-LES mode of
`lam_interfoam`. All plotted values are real kernel outputs written by
`scripts/gen_showcase_demo_data.py`; the browser only interpolates and draws them.

`build_suite_demos(hl_lam)` returns `(html, js)` for `build_gh_pages.py` to splice in.
"""
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_SEL = 'style="font-size:0.78rem; padding:0.2rem 0.4rem; border-radius:6px; border:1px solid #cbd5e1;"'

_HTML = """
  <section id="hydrostatics">
    <h2>13. Hull Hydrostatics &amp; Free-Trim Capsize Stability (<code class="inline">hydrostatics.lam</code>, 47 SLOC)</h2>
    <p>
      <code class="inline">lam_hydro/hydrostatics.lam</code> clips each hull cross-section against the heeled waterline with a branchless
      Green&rsquo;s-theorem edge clamp, integrates the stations into displaced volume and centre of buoyancy, and then solves the coupled
      <strong>2-DOF sinkage + trim equilibrium</strong> with two nested 12-step Pegasus root finders. Because the outer
      <code class="inline">map</code> over heel angles compiles to one GPU thread per angle, a full <strong>4,096-angle</strong> righting-arm
      curve is one Metal dispatch (<strong>1.25 ms</strong>, 3.28M coupled solves/s on the M1 per <code class="inline">lam_hydro/RESULTS.md</code>).
      Drag the heel slider (or drag across the GZ chart) to roll the hull and watch the equilibrium waterline, trim, and righting arm
      <em>GZ</em> respond; raise the centre of gravity <em>KG</em> to see the range of positive stability shrink.
    </p>

    <div class="viz-grid">
      <div class="card">
        <div class="viz-header">
          <div class="viz-title">Heeled Section at 2-DOF Equilibrium</div>
          <div class="viz-controls" style="display:flex; gap:0.4rem; flex-wrap:wrap;">
            <button type="button" id="hy-play-btn" class="db3d-btn">&#9654; Sweep</button>
            <input type="range" id="hy-heel" class="db3d-slider" min="0" max="__HY_MAX__" value="__HY_INIT__" step="1" aria-label="Heel angle">
            <select id="hy-station" __SEL__ aria-label="Station">__HY_STATIONS__</select>
          </div>
        </div>
        <canvas id="hy-hull-canvas" class="physics-canvas" width="590" height="390"></canvas>
        <div class="viz-footer">
          <span>5-station hard-chine hull &middot; &nabla; = __HY_VOL__ m&sup3; &middot; LCG = __HY_LCG__ m</span>
          <span id="hy-readout">&nbsp;</span>
        </div>
      </div>

      <div class="card">
        <div class="viz-header">
          <div class="viz-title">Righting Arm GZ(&phi;) &middot; 4,096 Metal Solves per Curve</div>
          <div class="viz-controls">
            <select id="hy-kg" __SEL__ aria-label="Centre of gravity height">__HY_KGS__</select>
          </div>
        </div>
        <canvas id="hy-gz-canvas" class="physics-canvas" width="500" height="390"></canvas>
        <div class="viz-footer">
          <span>Markers: <code class="inline">@g6_free_trim_stability</code> max GZ &amp; vanishing angle</span>
          <span id="hy-summary">&nbsp;</span>
        </div>
      </div>
    </div>

    <div class="tab-bar" data-tab-group="hydro13" style="margin-top:1.25rem;">
      <button class="tab-btn active" onclick="switchTab('hydro13', 'lam', this)">Complete hydrostatics.lam (__HY_SLOC__ Lines)</button>
      <button class="tab-btn" onclick="switchTab('hydro13', 'table', this)">Capsize Summary by KG</button>
    </div>
    <div class="tab-panel active" data-tab-panel="hydro13:lam">
      <div class="code-pane">
        <div class="code-head">
          <span class="lang-tag">lam_hydro/hydrostatics.lam &mdash; Green&rsquo;s-Theorem Section Clipping + Nested Pegasus 2-DOF Equilibrium</span>
          <span class="meta-tag emerald">__HY_N_ENTRIES__ Entrypoints &middot; Metal vs. C99 parity &le; __HY_PARITY__ on this sweep</span>
        </div>
        <pre class="code-body" style="max-height:420px; overflow-y:auto;">__HY_SRC__</pre>
      </div>
    </div>
    <div class="tab-panel" data-tab-panel="hydro13:table">
      <div class="table-wrap">
        <table>
          <thead><tr><th>KG (m)</th><th class="num">Trim at 0&deg; heel</th><th class="num">Max GZ (m)</th><th class="num">Vanishing angle</th><th class="num">Dynamic stability (m&middot;rad)</th></tr></thead>
          <tbody>__HY_ROWS__</tbody>
        </table>
      </div>
    </div>
  </section>

  <section id="froude-kernels">
    <h2>14. Froude-Blended 4-Image Panel Kernels (<code class="inline">froude.lay</code> / <code class="inline">froude.lam</code>, __FR_N_ENTRIES__ Entrypoints + Auto-Synthesized Jacobians)</h2>
    <p>
      <code class="inline">lam_froude/froude.lam</code> holds the influence kernels of a Morino boundary-element solver: exact two-triangle
      Katz&ndash;Plotkin constant <strong>source</strong> and <strong>doublet</strong> panel potentials and a vortex-core-regularized
      semi-infinite <strong>wake doublet</strong> strip, each summed over four images (the panel, its centreplane mirror, and two
      free-surface mirrors). The free-surface images carry the Froude-blended weight
      <em>w</em> = (1 &minus; <em>Fr</em>&sup2;) / (1 + <em>Fr</em>&sup2;): at rest the water surface acts as a rigid lid
      (<em>w</em> = +1), and at planing speed as a pressure-release surface (<em>w</em> = &minus;1) on which the potential vanishes.
      Move the speed slider to blend between the two. The field is sampled from the compiled kernels on a transverse plane; since each kernel is
      affine in <em>w</em>, the slider interpolates between real evaluations at <em>w</em> = 0 and <em>w</em> = 1
      (max residual __FR_LIN__ against a third evaluation at <em>w</em> = &minus;0.62).
    </p>

    <div class="viz-grid">
      <div class="card">
        <div class="viz-header">
          <div class="viz-title">Potential on the Transverse y&ndash;z Plane</div>
          <div class="viz-controls" style="display:flex; gap:0.4rem; flex-wrap:wrap;">
            <select id="fr-kernel" __SEL__ aria-label="Kernel">
              <option value="src" selected>Source potential B (@f2)</option>
              <option value="dbl">Doublet potential C (@f2)</option>
              <option value="wake">Wake doublet C_w (@f3)</option>
            </select>
            <input type="range" id="fr-speed" class="db3d-slider" min="0" max="60" value="12" step="1" aria-label="Speed">
          </div>
        </div>
        <canvas id="fr-field-canvas" class="physics-canvas" width="590" height="390"></canvas>
        <div class="viz-footer">
          <span id="fr-state">&nbsp;</span>
          <span id="fr-readout">Hover the field to inspect the potential</span>
        </div>
      </div>

      <div class="card">
        <div class="viz-header">
          <div class="viz-title">Image Weight w(U) &amp; Potential Along the Free Surface</div>
        </div>
        <canvas id="fr-side-canvas" class="physics-canvas" width="500" height="390"></canvas>
        <div class="viz-footer">
          <span>w(U) from <code class="inline">@f1_froude_weights</code> &middot; L<sub>hull</sub> = __FR_LHULL__ m</span>
          <span>121 &times; 61 field points per kernel</span>
        </div>
      </div>
    </div>

    <div class="tab-bar" data-tab-group="froude14" style="margin-top:1.25rem;">
      <button class="tab-btn active" onclick="switchTab('froude14', 'lam', this)">__FR_TAB_LABEL__</button>
      <button class="tab-btn" onclick="switchTab('froude14', 'entries', this)">The __FR_N_ENTRIES__ Entrypoints</button>
    </div>
    <div class="tab-panel active" data-tab-panel="froude14:lam">
      <div class="code-pane">
        <div class="code-head">
          <span class="lang-tag">lam_froude/froude.lam &mdash; Katz&ndash;Plotkin Source/Doublet + Wake Kernels, 4-Image Froude Blend, Reverse-Mode Jacobians</span>
          <span class="meta-tag emerald">Jacobians synthesized by <code>lam grad</code> &middot; 8 standalone .metal shaders</span>
        </div>
        <pre class="code-body" style="max-height:420px; overflow-y:auto;">__FR_SRC__</pre>
      </div>
    </div>
    <div class="tab-panel" data-tab-panel="froude14:entries">
      <div class="table-wrap">
        <table>
          <thead><tr><th>Entrypoint</th><th>Kernel</th><th>Stack effect</th></tr></thead>
          <tbody>__FR_ROWS__</tbody>
        </table>
      </div>
    </div>
  </section>

  <section id="les-waves">
    <h2>15. Switchable Turbulence Closure: SA-URANS vs. Vreman-LES on a Travelling Stokes Wave</h2>
    <p>
      <code class="inline">interfoam.lam</code> ships two interchangeable momentum predictors. <code class="inline">@if2_mom_sa_predict</code>
      (1st-order upwind + Spalart&ndash;Allmaras) builds up eddy viscosity along the sheared air&ndash;water interface of a wave that should be
      nearly inviscid, and that spurious viscosity drains the wave. <code class="inline">@if2_mom_les_predict</code> (2nd-order Favre TVD-LW +
      interface-damped Vreman 2004 sub-grid model) keeps the interface close to its initial viscosity. Below, the same
      <strong>30,720-cell periodic flume</strong> is run for __LS_PERIODS__ wave periods under both closures on the Metal pipeline: play the
      animation to watch the two free surfaces drift apart, with the background showing eddy viscosity relative to water.
    </p>

    <div class="viz-grid">
      <div class="card">
        <div class="viz-header">
          <div class="viz-title">Free Surface &eta;(x, t) over Eddy Viscosity &nu;<sub>t</sub> / &nu;<sub>water</sub></div>
          <div class="viz-controls" style="display:flex; gap:0.4rem; flex-wrap:wrap;">
            <button type="button" id="ls-play-btn" class="db3d-btn">&#9654; Play</button>
            <input type="range" id="ls-time" class="db3d-slider" min="0" max="__LS_MAX__" value="__LS_MAX__" step="1" aria-label="Time">
          </div>
        </div>
        <canvas id="ls-flume-canvas" class="physics-canvas" width="590" height="430"></canvas>
        <div class="viz-footer">
          <span>&lambda; = 0.96 m &middot; A&#8320; = 25 mm &middot; depth 0.44 m &middot; vertical axis stretched 2&times;</span>
          <span id="ls-readout">&nbsp;</span>
        </div>
      </div>

      <div class="card">
        <div class="viz-header">
          <div class="viz-title">Wave History: SA-URANS vs. Vreman-LES</div>
          <div class="viz-controls">
            <select id="ls-metric" __SEL__ aria-label="Metric">
              <option value="energy" selected>Mechanical energy retained (%)</option>
              <option value="amp">Fundamental amplitude A&#8321; (mm)</option>
              <option value="nu">Interface &nu;_t / &nu;_water (mean, log)</option>
            </select>
          </div>
        </div>
        <canvas id="ls-chart-canvas" class="physics-canvas" width="500" height="430"></canvas>
        <div class="viz-footer">
          <span>61 snapshots, 40 steps apart (&Delta;t = 1 ms)</span>
          <span id="ls-chart-readout">&nbsp;</span>
        </div>
      </div>
    </div>

    <div class="table-wrap" style="margin-top:1.25rem;">
      <table>
        <thead><tr><th>Validation case</th><th>Metric</th><th class="num">SA-URANS (upwind)</th><th class="num">Vreman-LES (TVD-LW)</th><th class="num">Reference</th></tr></thead>
        <tbody>__LS_ROWS__</tbody>
      </table>
    </div>
  </section>
"""

_JS = r"""
// ============================================================================
// 13. Hydrostatics: heeled section + GZ curve (real @g5 / @g6 Metal outputs)
// ============================================================================
const HY_DATA = __HY_DATA__;
const DEMO_FONT = '11px "JetBrains Mono", Menlo, monospace';
const DEMO_FONT_B = '600 11px -apple-system, BlinkMacSystemFont, sans-serif';
const HY_KG_COLORS = ['#38bdf8', '#34d399', '#fbbf24', '#fb923c', '#f87171'];
let hyTimer = null;

function hyState() {
  const i = +document.getElementById('hy-heel').value;
  const k = +document.getElementById('hy-kg').value;
  const c = HY_DATA.kg_cases[k];
  return { i: i, k: k, c: c, phi: HY_DATA.heel_rad[i], zwl: c.zwl_m[i], theta: c.trim_rad[i], gz: c.gz_m[i] };
}

function renderHyHull() {
  const canvas = document.getElementById('hy-hull-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const s = hyState();
  const sIdx = +document.getElementById('hy-station').value;
  const st = HY_DATA.hull_stations[sIdx];
  const cph = Math.cos(s.phi), sph = Math.sin(s.phi);
  // Station-local waterline in the heeled frame: z1 <= (zwl - x sin(theta)) / cos(theta)
  const wl = (s.zwl - st.x * Math.sin(s.theta)) / Math.cos(s.theta);
  const scale = Math.min((W - 40) / 5.0, (H - 40) / 3.3);
  const X = Y => W / 2 + Y * scale;
  const Zp = Z => H * 0.6 - (Z - wl) * scale;
  const heel = p => [p[0] * cph + p[1] * sph, -p[0] * sph + p[1] * cph];

  ctx.fillStyle = '#0b1120';
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = 'rgba(14, 116, 144, 0.30)';
  ctx.fillRect(0, Zp(wl), W, H - Zp(wl));

  function tracePoly(poly) {
    ctx.beginPath();
    poly.forEach((p, n) => {
      const q = heel(p);
      if (n === 0) ctx.moveTo(X(q[0]), Zp(q[1])); else ctx.lineTo(X(q[0]), Zp(q[1]));
    });
    ctx.closePath();
  }
  HY_DATA.hull_stations.forEach((o, n) => {
    if (n === sIdx) return;
    tracePoly(o.poly);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
    ctx.lineWidth = 1;
    ctx.stroke();
  });
  tracePoly(st.poly);
  ctx.fillStyle = 'rgba(226, 232, 240, 0.10)';
  ctx.fill();
  ctx.save();
  ctx.clip();
  ctx.fillStyle = 'rgba(56, 189, 248, 0.55)';
  ctx.fillRect(0, Zp(wl), W, H - Zp(wl));
  ctx.restore();
  tracePoly(st.poly);
  ctx.strokeStyle = '#e2e8f0';
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.strokeStyle = '#7dd3fc';
  ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.moveTo(0, Zp(wl)); ctx.lineTo(W, Zp(wl)); ctx.stroke();

  // Centre of gravity and the buoyancy line of action (GZ = Y_B - Y_G in the world frame)
  const kg = s.c.kg_m;
  const gY = kg * sph, gZ = kg * cph;
  const bY = gY + s.gz;
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = s.gz >= 0 ? '#34d399' : '#f87171';
  ctx.lineWidth = 1.4;
  ctx.beginPath(); ctx.moveTo(X(bY), 18); ctx.lineTo(X(bY), H - 14); ctx.stroke();
  ctx.setLineDash([]);
  ctx.lineWidth = 2.4;
  ctx.beginPath(); ctx.moveTo(X(gY), Zp(gZ)); ctx.lineTo(X(bY), Zp(gZ)); ctx.stroke();
  ctx.fillStyle = '#fbbf24';
  ctx.beginPath(); ctx.arc(X(gY), Zp(gZ), 4.5, 0, 2 * Math.PI); ctx.fill();
  ctx.font = DEMO_FONT_B;
  ctx.fillStyle = '#fbbf24';
  ctx.fillText('G', X(gY) - 14, Zp(gZ) - 7);
  ctx.fillStyle = s.gz >= 0 ? '#34d399' : '#f87171';
  ctx.textAlign = bY >= gY ? 'left' : 'right';
  ctx.fillText('buoyancy', X(bY) + (bY >= gY ? 6 : -6), 28);
  ctx.textAlign = 'left';

  ctx.font = DEMO_FONT;
  ctx.fillStyle = '#94a3b8';
  ctx.fillText('station x = ' + st.x.toFixed(1) + ' m  (view from astern, heeled to starboard)', 12, H - 10);
  ctx.fillStyle = s.gz >= 0 ? '#34d399' : '#f87171';
  ctx.fillText(s.gz >= 0 ? 'GZ > 0: righting moment' : 'GZ < 0: capsizing moment', 12, 18);

  const deg = v => (v * 180 / Math.PI);
  document.getElementById('hy-readout').textContent =
    'φ=' + deg(s.phi).toFixed(1) + '°  z_wl=' + s.zwl.toFixed(3) + ' m  θ=' + deg(s.theta).toFixed(2) + '°  GZ=' +
    (s.gz >= 0 ? '+' : '') + s.gz.toFixed(3) + ' m';
}

function renderHyGz() {
  const canvas = document.getElementById('hy-gz-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const padL = 46, padR = 14, padT = 20, padB = 36;
  const pw = W - padL - padR, ph = H - padT - padB;
  const s = hyState();
  const degMax = HY_DATA.heel_rad[HY_DATA.heel_rad.length - 1] * 180 / Math.PI;
  const yMin = -0.5, yMax = 0.9;
  const xPx = d => padL + (d / degMax) * pw;
  const yPx = v => padT + (1 - (v - yMin) / (yMax - yMin)) * ph;

  ctx.fillStyle = '#0b1120';
  ctx.fillRect(0, 0, W, H);
  ctx.font = DEMO_FONT;
  ctx.lineWidth = 1;
  for (let v = -0.4; v <= 0.81; v += 0.2) {
    ctx.strokeStyle = Math.abs(v) < 1e-9 ? 'rgba(226, 232, 240, 0.55)' : 'rgba(148, 163, 184, 0.16)';
    ctx.beginPath(); ctx.moveTo(padL, yPx(v)); ctx.lineTo(padL + pw, yPx(v)); ctx.stroke();
    ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'right';
    ctx.fillText(v.toFixed(1), padL - 6, yPx(v) + 4);
  }
  ctx.textAlign = 'center';
  for (let d = 0; d <= degMax; d += 20) {
    ctx.fillStyle = '#94a3b8';
    ctx.fillText(d + '°', xPx(d), H - padB + 16);
  }
  ctx.fillText('heel angle φ', padL + pw / 2, H - 6);
  ctx.save(); ctx.translate(12, padT + ph / 2); ctx.rotate(-Math.PI / 2);
  ctx.fillText('GZ (m)', 0, 0); ctx.restore();

  // Dynamic-stability area (positive GZ up to the vanishing angle) for the selected KG
  const avsDeg = s.c.summary.avs_rad * 180 / Math.PI;
  ctx.fillStyle = 'rgba(52, 211, 153, 0.13)';
  ctx.beginPath(); ctx.moveTo(xPx(0), yPx(0));
  HY_DATA.heel_rad.forEach((h, n) => {
    const d = h * 180 / Math.PI;
    if (d <= avsDeg) ctx.lineTo(xPx(d), yPx(Math.max(0, s.c.gz_m[n])));
  });
  ctx.lineTo(xPx(avsDeg), yPx(0)); ctx.closePath(); ctx.fill();

  HY_DATA.kg_cases.forEach((c, k) => {
    ctx.strokeStyle = HY_KG_COLORS[k];
    ctx.globalAlpha = (k === s.k) ? 1.0 : 0.38;
    ctx.lineWidth = (k === s.k) ? 2.6 : 1.3;
    ctx.beginPath();
    HY_DATA.heel_rad.forEach((h, n) => {
      const px = xPx(h * 180 / Math.PI), py = yPx(c.gz_m[n]);
      if (n === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
  });
  ctx.globalAlpha = 1.0;

  // @g6 summary markers
  let iMax = 0;
  s.c.gz_m.forEach((v, n) => { if (v > s.c.gz_m[iMax]) iMax = n; });
  ctx.fillStyle = '#f8fafc';
  ctx.beginPath(); ctx.arc(xPx(HY_DATA.heel_rad[iMax] * 180 / Math.PI), yPx(s.c.summary.max_gz_m), 4, 0, 2 * Math.PI); ctx.fill();
  ctx.strokeStyle = '#f87171'; ctx.setLineDash([4, 4]); ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.moveTo(xPx(avsDeg), yPx(0.22)); ctx.lineTo(xPx(avsDeg), yPx(-0.22)); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = '#f87171'; ctx.textAlign = 'center';
  ctx.fillText('vanishing ' + avsDeg.toFixed(1) + '°', Math.min(xPx(avsDeg), padL + pw - 52), yPx(0.22) - 5);

  // Current heel cursor
  const cd = s.phi * 180 / Math.PI;
  ctx.strokeStyle = 'rgba(248, 250, 252, 0.75)'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(xPx(cd), padT); ctx.lineTo(xPx(cd), padT + ph); ctx.stroke();
  ctx.fillStyle = HY_KG_COLORS[s.k];
  ctx.beginPath(); ctx.arc(xPx(cd), yPx(s.gz), 5, 0, 2 * Math.PI); ctx.fill();

  // Legend
  ctx.textAlign = 'left';
  HY_DATA.kg_cases.forEach((c, k) => {
    ctx.fillStyle = HY_KG_COLORS[k];
    ctx.globalAlpha = (k === s.k) ? 1.0 : 0.6;
    ctx.fillText('KG ' + c.kg_m.toFixed(2), padL + pw - 62, padT + 14 + k * 14);
  });
  ctx.globalAlpha = 1.0;

  document.getElementById('hy-summary').textContent =
    'max GZ ' + s.c.summary.max_gz_m.toFixed(3) + ' m · area ' + s.c.summary.dyn_area_m_rad.toFixed(3) + ' m·rad';
}

function renderHy() { renderHyHull(); renderHyGz(); }

function hyStop() {
  if (hyTimer) { clearInterval(hyTimer); hyTimer = null; }
  document.getElementById('hy-play-btn').innerHTML = '&#9654; Sweep';
}
document.getElementById('hy-play-btn').addEventListener('click', () => {
  if (hyTimer) { hyStop(); return; }
  const sl = document.getElementById('hy-heel');
  if (+sl.value >= +sl.max) sl.value = 0;
  document.getElementById('hy-play-btn').innerHTML = '&#9208; Pause';
  hyTimer = setInterval(() => {
    sl.value = Math.min(+sl.max, +sl.value + 3);
    renderHy();
    if (+sl.value >= +sl.max) hyStop();
  }, 40);
});
['hy-heel', 'hy-kg', 'hy-station'].forEach(id => {
  document.getElementById(id).addEventListener('input', renderHy);
});
(function () {
  const c = document.getElementById('hy-gz-canvas');
  let dragging = false;
  function setFromEvent(e) {
    const rect = c.getBoundingClientRect();
    const cx = (e.clientX - rect.left) * (c.width / rect.width);
    const f = Math.min(1, Math.max(0, (cx - 46) / (c.width - 46 - 14)));
    const sl = document.getElementById('hy-heel');
    sl.value = Math.round(f * +sl.max);
    hyStop();
    renderHy();
  }
  c.addEventListener('pointerdown', e => { dragging = true; c.setPointerCapture(e.pointerId); setFromEvent(e); });
  c.addEventListener('pointermove', e => { if (dragging) setFromEvent(e); });
  c.addEventListener('pointerup', () => { dragging = false; });
  c.addEventListener('pointercancel', () => { dragging = false; });
})();
renderHy();

// ============================================================================
// 14. Froude-blended 4-image kernels (real @f1 / @f2 / @f3 outputs, affine in w)
// ============================================================================
const FR_DATA = __FR_DATA__;
const FR_GEOM = { padL: 14, padT: 14, zTop: 0.42 };
const frScaleCache = {};

function frWeight() {
  const i = +document.getElementById('fr-speed').value;
  const m = FR_DATA.froude_map;
  const u = m.speed_mps[i];
  return { u: u, w: m.w_hull[i], fr: u / Math.sqrt(m.gravity * m.l_hull_m) };
}
function frFieldAt(key, i, j, w) {
  const a = FR_DATA.fields[key + '_w0'][i][j], b = FR_DATA.fields[key + '_w1'][i][j];
  return a + w * (b - a);
}
function frScale(key) {
  if (frScaleCache[key]) return frScaleCache[key];
  const vals = [];
  ['_w0', '_w1'].forEach(sfx => FR_DATA.fields[key + sfx].forEach(col => col.forEach(v => vals.push(Math.abs(v)))));
  vals.sort((a, b) => a - b);
  frScaleCache[key] = vals[Math.floor(vals.length * 0.985)] || 1;
  return frScaleCache[key];
}
function frColor(t) {
  // Diverging: negative -> blue, zero -> near-black, positive -> orange
  const a = Math.pow(Math.min(1, Math.abs(t)), 0.55);
  if (t >= 0) return [Math.round(11 + a * 240), Math.round(17 + a * 150), Math.round(32 + a * 20)];
  return [Math.round(11 + a * 45), Math.round(17 + a * 172), Math.round(32 + a * 216)];
}
function frLayout(canvas) {
  const p = FR_DATA.plane;
  const spanY = p.y_max - p.y_min, spanZ = FR_GEOM.zTop - p.z_min;
  const scale = Math.min((canvas.width - 2 * FR_GEOM.padL) / spanY, (canvas.height - FR_GEOM.padT - 30) / spanZ);
  const x0 = (canvas.width - spanY * scale) / 2;
  return {
    scale: scale, x0: x0,
    X: y => x0 + (y - p.y_min) * scale,
    Y: z => FR_GEOM.padT + (FR_GEOM.zTop - z) * scale,
  };
}

function renderFrField() {
  const canvas = document.getElementById('fr-field-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const key = document.getElementById('fr-kernel').value;
  const st = frWeight();
  const p = FR_DATA.plane;
  const L = frLayout(canvas);
  const vmax = frScale(key);

  ctx.fillStyle = '#0b1120';
  ctx.fillRect(0, 0, W, H);

  const off = document.createElement('canvas');
  off.width = p.ny; off.height = p.nz;
  const octx = off.getContext('2d');
  const img = octx.createImageData(p.ny, p.nz);
  for (let j = 0; j < p.nz; j++) {
    for (let i = 0; i < p.ny; i++) {
      const c = frColor(frFieldAt(key, i, j, st.w) / vmax);
      const o = ((p.nz - 1 - j) * p.ny + i) * 4;
      img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, L.X(p.y_min), L.Y(p.z_max), (p.y_max - p.y_min) * L.scale, (p.z_max - p.z_min) * L.scale);

  // Air band above the free surface holds the two weighted free-surface images
  ctx.fillStyle = '#111a2e';
  ctx.fillRect(L.X(p.y_min), L.Y(FR_GEOM.zTop), (p.y_max - p.y_min) * L.scale, (FR_GEOM.zTop - p.z_max) * L.scale);
  ctx.strokeStyle = '#7dd3fc'; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(L.X(p.y_min), L.Y(0)); ctx.lineTo(L.X(p.y_max), L.Y(0)); ctx.stroke();
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)'; ctx.setLineDash([3, 4]); ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(L.X(0), L.Y(FR_GEOM.zTop)); ctx.lineTo(L.X(0), L.Y(p.z_min)); ctx.stroke();
  ctx.setLineDash([]);

  // Singularity cross-section (panel or wake strip) and its three images
  const quad = key === 'wake' ? FR_DATA.wake.quad : FR_DATA.panel.verts;
  const ys = quad.map(v => v[1]), zs = quad.map(v => v[2]);
  const yA = Math.min.apply(null, ys), yB = Math.max.apply(null, ys);
  const zAt = yv => { let s = 0, n = 0; quad.forEach(v => { if (Math.abs(v[1] - yv) < 1e-6) { s += v[2]; n++; } }); return s / n; };
  const zA = zAt(yA), zB = zAt(yB);
  function seg(sy, sz, col, lw, dash) {
    ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash || []);
    ctx.beginPath(); ctx.moveTo(L.X(sy * yA), L.Y(sz * zA)); ctx.lineTo(L.X(sy * yB), L.Y(sz * zB)); ctx.stroke();
    ctx.setLineDash([]);
  }
  const imgCol = st.w >= 0 ? 'rgba(251, 191, 36, ' : 'rgba(56, 189, 248, ';
  const imgA = (0.25 + 0.75 * Math.abs(st.w)).toFixed(2);
  seg(1, 1, '#f8fafc', 3);
  seg(-1, 1, '#f8fafc', 2, [4, 3]);
  seg(1, -1, imgCol + imgA + ')', 3);
  seg(-1, -1, imgCol + imgA + ')', 2, [4, 3]);

  ctx.font = DEMO_FONT;
  ctx.fillStyle = '#cbd5e1'; ctx.textAlign = 'left';
  ctx.fillText(key === 'wake' ? 'wake strip' : 'panel', L.X(yB) + 6, L.Y(zB) + 4);
  ctx.fillText('y-mirror', L.X(-yB) - 58, L.Y(zB) + 4);
  ctx.fillStyle = st.w >= 0 ? '#fbbf24' : '#38bdf8';
  ctx.fillText('free-surface images × w = ' + (st.w >= 0 ? '+' : '') + st.w.toFixed(2), L.X(p.y_max) - 220, L.Y(0) - 5);
  ctx.fillStyle = '#7dd3fc';
  ctx.fillText('free surface z = 0', L.X(p.y_min) + 6, L.Y(0) - 5);
  ctx.fillStyle = '#94a3b8';
  ctx.textAlign = 'right';
  ctx.fillText('x = ' + (key === 'wake' ? p.x_wake_m.toFixed(2) + ' m (0.40 m aft of trailing edge)' : p.x_panel_m.toFixed(2) + ' m (through panel centroid)'),
    L.X(p.y_max) - 6, L.Y(p.z_min) - 6);
  ctx.textAlign = 'left';

  // Colour bar
  const cbW = 150, cbX = L.X(p.y_min), cbY = H - 13;
  for (let n = 0; n < cbW; n++) {
    const c = frColor((n / (cbW - 1)) * 2 - 1);
    ctx.fillStyle = 'rgb(' + c[0] + ',' + c[1] + ',' + c[2] + ')';
    ctx.fillRect(cbX + n, cbY, 1, 7);
  }
  ctx.fillStyle = '#94a3b8';
  ctx.fillText('−' + vmax.toFixed(3), cbX + cbW + 6, cbY + 7);
  ctx.fillText('… +' + vmax.toFixed(3), cbX + cbW + 58, cbY + 7);

  document.getElementById('fr-state').textContent =
    'U = ' + st.u.toFixed(2) + ' m/s · Fr = ' + st.fr.toFixed(2) + ' · w = ' + (st.w >= 0 ? '+' : '') + st.w.toFixed(3);
}

function renderFrSide() {
  const canvas = document.getElementById('fr-side-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const key = document.getElementById('fr-kernel').value;
  const st = frWeight();
  const m = FR_DATA.froude_map, p = FR_DATA.plane;
  const padL = 46, padR = 14;
  const pw = W - padL - padR;

  ctx.fillStyle = '#0b1120';
  ctx.fillRect(0, 0, W, H);
  ctx.font = DEMO_FONT;

  // --- Top: w(U) ---
  const t0 = 26, th = 132;
  const uMax = m.speed_mps[m.speed_mps.length - 1];
  const ux = u => padL + (u / uMax) * pw;
  const wy = w => t0 + (1 - (w + 1) / 2) * th;
  [-1, 0, 1].forEach(v => {
    ctx.strokeStyle = v === 0 ? 'rgba(226, 232, 240, 0.4)' : 'rgba(148, 163, 184, 0.16)';
    ctx.beginPath(); ctx.moveTo(padL, wy(v)); ctx.lineTo(padL + pw, wy(v)); ctx.stroke();
    ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'right';
    ctx.fillText((v > 0 ? '+' : '') + v, padL - 6, wy(v) + 4);
  });
  ctx.textAlign = 'center';
  for (let u = 0; u <= uMax; u += 3) ctx.fillText(u + '', ux(u), t0 + th + 15);
  ctx.fillText('speed U (m/s)', padL + pw / 2, t0 + th + 29);
  ctx.textAlign = 'left';
  ctx.fillStyle = '#fbbf24'; ctx.fillText('rigid lid (w = +1)', padL + pw - 122, wy(1) + 14);
  ctx.fillStyle = '#38bdf8'; ctx.fillText('pressure release (w = −1)', padL + 8, wy(-1) - 6);
  ctx.strokeStyle = '#e2e8f0'; ctx.lineWidth = 2.2;
  ctx.beginPath();
  m.speed_mps.forEach((u, n) => { if (n === 0) ctx.moveTo(ux(u), wy(m.w_hull[n])); else ctx.lineTo(ux(u), wy(m.w_hull[n])); });
  ctx.stroke();
  ctx.fillStyle = st.w >= 0 ? '#fbbf24' : '#38bdf8';
  ctx.beginPath(); ctx.arc(ux(st.u), wy(st.w), 5.5, 0, 2 * Math.PI); ctx.fill();
  ctx.fillStyle = '#cbd5e1';
  ctx.fillText('image weight w', padL + 4, t0 - 9);

  // --- Bottom: potential along the free surface row (z = 0) ---
  const b0 = 226, bh = 124;
  const jTop = p.nz - 1;
  let vmax = 1e-9;
  for (let i = 0; i < p.ny; i++) {
    vmax = Math.max(vmax, Math.abs(frFieldAt(key, i, jTop, 1)), Math.abs(frFieldAt(key, i, jTop, -1)));
  }
  const yx = i => padL + (i / (p.ny - 1)) * pw;
  const vy = v => b0 + bh / 2 - (v / vmax) * (bh / 2 - 4);
  ctx.strokeStyle = 'rgba(226, 232, 240, 0.4)'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(padL, vy(0)); ctx.lineTo(padL + pw, vy(0)); ctx.stroke();
  function row(w, col, lw, dash) {
    ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash || []);
    ctx.beginPath();
    for (let i = 0; i < p.ny; i++) {
      const py = vy(frFieldAt(key, i, jTop, w));
      if (i === 0) ctx.moveTo(yx(i), py); else ctx.lineTo(yx(i), py);
    }
    ctx.stroke(); ctx.setLineDash([]);
  }
  row(1, 'rgba(251, 191, 36, 0.55)', 1.2, [4, 3]);
  row(-1, 'rgba(56, 189, 248, 0.55)', 1.2, [4, 3]);
  row(st.w, '#f8fafc', 2.4);
  ctx.fillStyle = '#cbd5e1'; ctx.textAlign = 'left';
  ctx.fillText('potential on the free surface (z = 0) at current w', padL + 4, b0 - 9);
  ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'left';
  ctx.fillText('+' + vmax.toFixed(3), padL + 4, vy(vmax) + 10);
  ctx.textAlign = 'right';
  ctx.fillText('0', padL - 6, vy(0) + 4);
  ctx.textAlign = 'center';
  [-1, -0.5, 0, 0.5, 1].forEach(yv => ctx.fillText(yv.toFixed(1), padL + ((yv - p.y_min) / (p.y_max - p.y_min)) * pw, b0 + bh + 14));
  ctx.fillText('transverse position y (m)', padL + pw / 2, b0 + bh + 28);
  ctx.textAlign = 'left';
}

function renderFr() { renderFrField(); renderFrSide(); }
document.getElementById('fr-kernel').addEventListener('change', renderFr);
document.getElementById('fr-speed').addEventListener('input', renderFr);
(function () {
  const c = document.getElementById('fr-field-canvas');
  c.addEventListener('mousemove', e => {
    const rect = c.getBoundingClientRect();
    const cx = (e.clientX - rect.left) * (c.width / rect.width);
    const cy = (e.clientY - rect.top) * (c.height / rect.height);
    const p = FR_DATA.plane, L = frLayout(c);
    const y = p.y_min + (cx - L.x0) / L.scale;
    const z = FR_GEOM.zTop - (cy - FR_GEOM.padT) / L.scale;
    if (y < p.y_min || y > p.y_max || z < p.z_min || z > p.z_max) return;
    const i = Math.round((y - p.y_min) / (p.y_max - p.y_min) * (p.ny - 1));
    const j = Math.round((z - p.z_min) / (p.z_max - p.z_min) * (p.nz - 1));
    const key = document.getElementById('fr-kernel').value;
    const v = frFieldAt(key, i, j, frWeight().w);
    const name = { src: 'B', dbl: 'C', wake: 'C_w' }[key];
    document.getElementById('fr-readout').textContent =
      '(y=' + y.toFixed(2) + ' m, z=' + z.toFixed(2) + ' m) → ' + name + ' = ' + (v >= 0 ? '+' : '') + v.toFixed(4);
  });
})();
renderFr();

// ============================================================================
// 15. SA-URANS vs. Vreman-LES Stokes wave (real Metal pipeline snapshots)
// ============================================================================
const LS_DATA = __LS_DATA__;
const LS_MODELS = [
  { key: 'sa_upwind', label: 'SA-URANS + 1st-order upwind', color: '#fbbf24' },
  { key: 'vreman_les', label: 'Vreman-LES + 2nd-order TVD-LW', color: '#38bdf8' },
];
let lsTimer = null;

function lsNuColor(r) {
  // log scale 1x .. 200x water viscosity: deep navy -> teal -> yellow
  const t = Math.min(1, Math.max(0, Math.log(Math.max(1, r)) / Math.log(200)));
  const stops = [[14, 23, 48], [30, 64, 120], [20, 140, 150], [120, 200, 110], [250, 220, 70]];
  const f = t * (stops.length - 1), n = Math.min(stops.length - 2, Math.floor(f)), u = f - n;
  return stops[n].map((c, q) => Math.round(c + u * (stops[n + 1][q] - c)));
}

function renderLsFlume() {
  const canvas = document.getElementById('ls-flume-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const f = +document.getElementById('ls-time').value;
  const su = LS_DATA.setup;
  const izA = 16, izB = 30;                       // rows drawn: z = 0.30 .. 0.60 m
  const zLo = (izA - 1) * su.dx, zHi = izB * su.dx;
  const padL = 44, padR = 12, panelH = 168, gap = 34, top = 26;
  const pw = W - padL - padR;
  const lx = su.nx * su.dx;

  ctx.fillStyle = '#0b1120';
  ctx.fillRect(0, 0, W, H);
  ctx.font = DEMO_FONT;

  LS_MODELS.forEach((m, n) => {
    const frames = LS_DATA.models[m.key].frames;
    const fr = frames[f];
    const y0 = top + n * (panelH + gap);
    const zy = z => y0 + (1 - (z - zLo) / (zHi - zLo)) * panelH;
    const nuFrame = frames[Math.floor(f / 5) * 5];
    const nu = nuFrame.nu_ratio_xz;

    const rows = izB - izA + 1;
    const off = document.createElement('canvas');
    off.width = su.nx; off.height = rows;
    const octx = off.getContext('2d');
    const img = octx.createImageData(su.nx, rows);
    for (let r = 0; r < rows; r++) {
      const iz = izA + r;
      for (let ix = 0; ix < su.nx; ix++) {
        const c = lsNuColor(nu[ix][iz - su.nu_slice_iz_lo]);
        const o = ((rows - 1 - r) * su.nx + ix) * 4;
        img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, padL, y0, pw, panelH);

    // Initial crest / trough levels and still-water line
    ctx.setLineDash([3, 4]); ctx.lineWidth = 1;
    ctx.strokeStyle = 'rgba(248, 250, 252, 0.35)';
    [LS_DATA.initial.eta_crest_mm, LS_DATA.initial.eta_trough_mm].forEach(e => {
      ctx.beginPath(); ctx.moveTo(padL, zy(su.h0 + e / 1000)); ctx.lineTo(padL + pw, zy(su.h0 + e / 1000)); ctx.stroke();
    });
    ctx.setLineDash([]);

    ctx.strokeStyle = '#f8fafc'; ctx.lineWidth = 2.2;
    ctx.beginPath();
    for (let ix = 0; ix < su.nx; ix++) {
      const px = padL + ((ix + 0.5) / su.nx) * pw, py = zy(su.h0 + fr.eta_mm[ix] / 1000);
      if (ix === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();

    ctx.fillStyle = m.color; ctx.textAlign = 'left'; ctx.font = DEMO_FONT_B;
    ctx.fillText(m.label, padL, y0 - 7);
    ctx.font = DEMO_FONT;
    ctx.fillStyle = '#cbd5e1'; ctx.textAlign = 'right';
    ctx.fillText('A₁ = ' + fr.A1_mm.toFixed(1) + ' mm · interface ν_t = ' + fr.iface_nu_mean.toFixed(0) + '× water', padL + pw, y0 - 7);
    ctx.fillStyle = '#94a3b8';
    [0.30, 0.44, 0.60].forEach(z => ctx.fillText(z.toFixed(2), padL - 5, zy(z) + (z === 0.60 ? 9 : z === 0.30 ? -1 : 4)));
  });

  // x axis + colour bar
  const yAx = top + 2 * panelH + gap + 14;
  ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'center';
  for (let x = 0; x <= lx + 1e-9; x += 0.48) {
    ctx.textAlign = x > lx - 0.01 ? 'right' : 'center';
    ctx.fillText(x.toFixed(2) + (x > lx - 0.01 ? ' m' : ''), padL + (x / lx) * pw, yAx);
  }
  ctx.textAlign = 'left';
  const cbX = padL, cbY = H - 13, cbW = 150;
  for (let n = 0; n < cbW; n++) {
    const c = lsNuColor(Math.pow(200, n / (cbW - 1)));
    ctx.fillStyle = 'rgb(' + c[0] + ',' + c[1] + ',' + c[2] + ')';
    ctx.fillRect(cbX + n, cbY, 1, 7);
  }
  ctx.fillStyle = '#94a3b8';
  ctx.fillText('ν_t/ν_water 1×…200× (log) · dashed: initial crest/trough', cbX + cbW + 8, cbY + 7);

  const t = LS_DATA.models.sa_upwind.frames[f].t_s;
  document.getElementById('ls-readout').textContent =
    't = ' + t.toFixed(2) + ' s (' + (t / su.T_s).toFixed(2) + ' periods)';
}

function lsMetric(fr, metric) {
  if (metric === 'energy') return 100 * fr.mech_energy_J / LS_DATA.initial.mech_energy_J;
  if (metric === 'amp') return fr.A1_mm;
  return Math.log10(Math.max(1, fr.iface_nu_mean));
}

function renderLsChart() {
  const canvas = document.getElementById('ls-chart-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const padL = 46, padR = 14, padT = 24, padB = 40;
  const pw = W - padL - padR, ph = H - padT - padB;
  const metric = document.getElementById('ls-metric').value;
  const f = +document.getElementById('ls-time').value;
  const su = LS_DATA.setup;
  const tMax = su.steps * su.dt_s;
  const cfg = {
    energy: { lo: 60, hi: 102, ticks: [60, 70, 80, 90, 100], fmt: v => v + '%' },
    amp: { lo: 18, hi: 26, ticks: [18, 20, 22, 24, 26], fmt: v => v + '' },
    nu: { lo: 0, hi: Math.log10(300), ticks: [0, 1, 2], fmt: v => Math.pow(10, v) + '×' },
  }[metric];
  const xPx = t => padL + (t / tMax) * pw;
  const yPx = v => padT + (1 - (v - cfg.lo) / (cfg.hi - cfg.lo)) * ph;

  ctx.fillStyle = '#0b1120';
  ctx.fillRect(0, 0, W, H);
  ctx.font = DEMO_FONT;
  cfg.ticks.forEach(v => {
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    ctx.beginPath(); ctx.moveTo(padL, yPx(v)); ctx.lineTo(padL + pw, yPx(v)); ctx.stroke();
    ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'right';
    ctx.fillText(cfg.fmt(v), padL - 6, yPx(v) + 4);
  });
  ctx.textAlign = 'center';
  for (let n = 0; n * su.T_s <= tMax; n++) {
    ctx.fillStyle = '#94a3b8';
    ctx.fillText(n + 'T', xPx(n * su.T_s), H - padB + 16);
  }
  ctx.fillText('time (wave periods, T = ' + su.T_s.toFixed(3) + ' s)', padL + pw / 2, H - 8);

  const cur = [];
  LS_MODELS.forEach((m, n) => {
    const frames = LS_DATA.models[m.key].frames;
    ctx.strokeStyle = m.color; ctx.lineWidth = 2.4;
    ctx.beginPath();
    frames.forEach((fr, q) => {
      const px = xPx(fr.t_s), py = yPx(lsMetric(fr, metric));
      if (q === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.fillStyle = m.color;
    ctx.beginPath(); ctx.arc(xPx(frames[f].t_s), yPx(lsMetric(frames[f], metric)), 5, 0, 2 * Math.PI); ctx.fill();
    ctx.textAlign = 'left';
    ctx.fillText(m.label, padL + 8, padT + 14 + n * 15);
    cur.push(frames[f]);
  });
  const tc = cur[0].t_s;
  ctx.strokeStyle = 'rgba(248, 250, 252, 0.6)'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(xPx(tc), padT); ctx.lineTo(xPx(tc), padT + ph); ctx.stroke();

  const show = fr => metric === 'energy' ? (100 * fr.mech_energy_J / LS_DATA.initial.mech_energy_J).toFixed(1) + '%'
    : metric === 'amp' ? fr.A1_mm.toFixed(2) + ' mm' : fr.iface_nu_mean.toFixed(1) + '×';
  document.getElementById('ls-chart-readout').textContent = 'SA ' + show(cur[0]) + ' · LES ' + show(cur[1]);
}

function renderLs() { renderLsFlume(); renderLsChart(); }
function lsStop() {
  if (lsTimer) { clearInterval(lsTimer); lsTimer = null; }
  document.getElementById('ls-play-btn').innerHTML = '&#9654; Play';
}
document.getElementById('ls-play-btn').addEventListener('click', () => {
  if (lsTimer) { lsStop(); return; }
  const sl = document.getElementById('ls-time');
  if (+sl.value >= +sl.max) sl.value = 0;
  document.getElementById('ls-play-btn').innerHTML = '&#9208; Pause';
  lsTimer = setInterval(() => {
    sl.value = +sl.value + 1;
    renderLs();
    if (+sl.value >= +sl.max) lsStop();
  }, 110);
});
document.getElementById('ls-time').addEventListener('input', () => { lsStop(); renderLs(); });
document.getElementById('ls-metric').addEventListener('change', renderLsChart);
renderLs();
"""


def _load(*parts):
    with open(os.path.join(ROOT, *parts)) as f:
        return json.load(f)


def _read(*parts):
    with open(os.path.join(ROOT, *parts)) as f:
        return f.read().strip()


def _esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _sci(v):
    m, e = f"{v:.1e}".split("e")
    return f"{m}&times;10<sup>{int(e)}</sup>".replace("-", "&minus;")


def _les_rows(v):
    st, db, ma, fo = v["stokes_wave_31k"], v["dambreak_102k"]["models"], v["marin_573k"], v["foil_breaking_1m"]
    sa_s, le_s = st["models"]["sa_upwind"], st["models"]["vreman_les"]
    sa_m, le_m = ma["baseline_sa_upwind"], ma["vreman_les"]
    sa_f, le_f = fo["baseline_sa_upwind"], fo["vreman_les"]
    rows = [
        ("Stokes wave &middot; 30,720 cells", "Mechanical energy retained after 3 periods",
         f"{sa_s['energy_retention'] * 100:.1f}%", f"<strong>{le_s['energy_retention'] * 100:.1f}%</strong>", "100% (inviscid)"),
        ("", "Mean interface &nu;<sub>t</sub> / &nu;<sub>water</sub> at end",
         f"{sa_s['final']['iface_nu_over_nuw_mean']:.1f}&times;", f"<strong>{le_s['final']['iface_nu_over_nuw_mean']:.1f}&times;</strong>",
         f"{st['initial']['iface_nu_over_nuw_mean']:.0f}&times; (initial)"),
        ("", "GPU time per step", f"{sa_s['ms_per_step']:.2f} ms", f"{le_s['ms_per_step']:.2f} ms", "&mdash;"),
        ("Dam break &middot; 102,400 cells", "Surge-front RMSE vs. Martin &amp; Moyce (X/a)",
         f"<strong>{db['sa_upwind']['martin_moyce_rmse']:.3f}</strong>", f"{db['vreman_les']['martin_moyce_rmse']:.3f}", "0 (experiment)"),
        ("", "GPU time per step", f"{db['sa_upwind']['gpu_ms_per_step']:.2f} ms", f"{db['vreman_les']['gpu_ms_per_step']:.2f} ms", "&mdash;"),
        ("MARIN dam break &middot; 573,440 cells", "P1 impact pressure peak",
         f"{sa_m['P1_peak_kPa']:.2f} kPa", f"<strong>{le_m['P1_peak_kPa']:.2f} kPa</strong>", "9.76 kPa (25 ms avg.)"),
        ("", "Wave probe RMSE (H4 / H2)",
         f"<strong>{sa_m['H4_rmse_m'] * 1000:.1f} / {sa_m['H2_rmse_m'] * 1000:.1f} mm</strong>",
         f"{le_m['H4_rmse_m'] * 1000:.1f} / {le_m['H2_rmse_m'] * 1000:.1f} mm", "0 (experiment)"),
        ("", "GPU time per step", f"{sa_m['ms_per_step']:.2f} ms", f"{le_m['ms_per_step']:.2f} ms", "&mdash;"),
        ("Breaking hydrofoil wave &middot; 1.11M cells", "Strut ventilation depth",
         f"{sa_f['strut_ventilation_depth_mm']:.0f} mm", f"{le_f['strut_ventilation_depth_mm']:.0f} mm", "&mdash;"),
        ("", "Interface thickness (cells)",
         f"{sa_f['eff_interface_thickness_cells']:.3f}", f"{le_f['eff_interface_thickness_cells']:.3f}", "&mdash;"),
        ("", "GPU time per step", f"{sa_f['ms_per_step']:.2f} ms", f"{le_f['ms_per_step']:.2f} ms", "&mdash;"),
    ]
    return "".join(
        f'<tr><td>{"<strong>" + c + "</strong>" if c else ""}</td><td>{m}</td><td class="num">{a}</td>'
        f'<td class="num">{b}</td><td class="num">{r}</td></tr>'
        for c, m, a, b, r in rows
    )


def build_suite_demos(hl_lam):
    hy = _load("lam_hydro", "stability_sweep_results.json")
    fr = _load("lam_froude", "kernel_field_results.json")
    ls = _load("lam_interfoam", "les_stokes_anim.json")
    les_val = _load("lam_interfoam", "les_validation_results.json")
    hy_src = _read("lam_hydro", "hydrostatics.lam")
    fr_src_full = _read("lam_froude", "froude.lam")
    # The `lam grad`-synthesized adjoint words are 30-160 kB single lines: show their heads only.
    fr_lines, fr_elided = [], 0
    for line in fr_src_full.splitlines():
        if len(line) > 1500:
            fr_elided += 1
            fr_lines.append(f"{line[:150].rstrip()} ...   # [{len(line):,} characters synthesized by `lam grad`, elided]")
        else:
            fr_lines.append(line)
    fr_src = "\n".join(fr_lines)
    fr_probs = _load("lam_froude", "problems.json")
    hy_probs = _load("lam_hydro", "problems.json")

    n_heel = len(hy["heel_rad"])
    mid = len(hy["hull_stations"]) // 2
    stations = "".join(
        f'<option value="{i}"{" selected" if i == mid else ""}>Station x = {s["x"]:.1f} m</option>'
        for i, s in enumerate(hy["hull_stations"])
    )
    kg_default = min(range(len(hy["kg_cases"])), key=lambda i: abs(hy["kg_cases"][i]["kg_m"] - 0.72))
    kgs = "".join(
        f'<option value="{i}"{" selected" if i == kg_default else ""}>KG = {c["kg_m"]:.2f} m</option>'
        for i, c in enumerate(hy["kg_cases"])
    )
    hy_rows = "".join(
        f'<tr><td><strong>{c["kg_m"]:.2f}</strong></td><td class="num">{math.degrees(c["summary"]["trim0_rad"]):+.2f}&deg;</td>'
        f'<td class="num">{c["summary"]["max_gz_m"]:.3f}</td><td class="num">{math.degrees(c["summary"]["avs_rad"]):.1f}&deg;</td>'
        f'<td class="num">{c["summary"]["dyn_area_m_rad"]:.3f}</td></tr>'
        for c in hy["kg_cases"]
    )
    _FROUDE_EFFECT_FALLBACK = {
        "bodyDual3": "pts panels -- Buf2D[(Dual2[F32], Dual2[F32])]",
        "wakeDual3": "pts wakes -- Buf2D[Dual2[F32]]",
    }
    fr_rows = "".join(
        f'<tr><td><code class="inline">@{_esc(p["id"])}</code></td>'
        f'<td>{_esc(p.get("title", p["id"]))}</td>'
        f'<td><code class="inline">{_esc(p.get("effect") or _FROUDE_EFFECT_FALLBACK.get(p["id"], "—"))}</code></td></tr>'
        for p in fr_probs
    )
    fr_sloc = len(fr_src.splitlines())
    fr_tab_label = (
        f"froude.lam ({fr_sloc} Lines, {fr_elided} Synthesized Adjoint Words Abbreviated)"
        if fr_elided > 0
        else f"froude.lam ({fr_sloc} Lines)"
    )

    html = _HTML
    for key, val in {
        "__SEL__": _SEL,
        "__HY_MAX__": str(n_heel - 1),
        "__HY_INIT__": str(round(math.radians(30.0) / hy["heel_rad"][-1] * (n_heel - 1))),
        "__HY_STATIONS__": stations,
        "__HY_KGS__": kgs,
        "__HY_VOL__": f'{hy["target_vol_m3"]:.1f}',
        "__HY_LCG__": f'{hy["lcg_m"]:.1f}',
        "__HY_SLOC__": str(len(hy_src.splitlines())),
        "__HY_N_ENTRIES__": str(len(hy_probs)),
        "__HY_PARITY__": _sci(max(c["metal_vs_c99_max_abs"] for c in hy["kg_cases"])),
        "__HY_SRC__": hl_lam(hy_src),
        "__HY_ROWS__": hy_rows,
        "__FR_LIN__": _sci(fr["affine_in_w_max_residual"]),
        "__FR_LHULL__": f'{fr["froude_map"]["l_hull_m"]:.1f}',
        "__FR_TAB_LABEL__": fr_tab_label,
        "__FR_N_ENTRIES__": str(len(fr_probs)),
        "__FR_SRC__": hl_lam(fr_src),
        "__FR_ROWS__": fr_rows,
        "__LS_PERIODS__": f'{ls["setup"]["steps"] * ls["setup"]["dt_s"] / ls["setup"]["T_s"]:.2f}',
        "__LS_MAX__": str(len(ls["models"]["sa_upwind"]["frames"]) - 1),
        "__LS_ROWS__": _les_rows(les_val),
    }.items():
        html = html.replace(key, val)

    js = _JS
    for key, val in {"__HY_DATA__": hy, "__FR_DATA__": fr, "__LS_DATA__": ls}.items():
        js = js.replace(key, json.dumps(val, separators=(",", ":")))
    return html, js
