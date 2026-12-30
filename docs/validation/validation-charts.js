(() => {
  // 1. Render zero-dependency interactive SVG charts for this page's DATA
  // Series tuple format (backward compatible):
  //   [label, pts, colorIdx?, dashIdx?, isRef?, errSpec?]
  // where pts are [x, y] or [x, y, yErr], and optional errSpec is:
  //   { rel: 0.039 } (95% relative E1/UQ half-width), { abs: 0.05 }, or a number (relative).
  const DATA = window.VALIDATION_CHARTS || {};
  const C = ['var(--s0)', 'var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)'];
  const DASH = ['', '6 4', '9 3 2 3'];
  const near = (p, x) => p.reduce((a, b) => (Math.abs(b[0] - x) < Math.abs(a[0] - x) ? b : a));
  const nice = (span, n) => {
    const r = span / Math.max(1, n);
    const p = 10 ** Math.floor(Math.log10(r || 1));
    const f = r / p;
    return (f <= 1.2 ? 1 : f <= 2.2 ? 2 : f <= 5.5 ? 5 : 10) * p;
  };
  const fmt = (v) => (Math.abs(v) < 1e-10 ? '0' : +v.toFixed(Math.abs(v) < 1 ? 3 : Math.abs(v) < 10 ? 2 : 1));
  const isRef = (s) => Boolean(s[4]);
  const errOf = (s, p) => {
    if (p.length >= 3 && typeof p[2] === 'number' && Number.isFinite(p[2])) return Math.abs(p[2]);
    const spec = s[5];
    if (!spec) return 0;
    if (typeof spec === 'number' && Number.isFinite(spec)) return Math.abs(p[1]) * Math.abs(spec);
    if (typeof spec === 'object') {
      if (typeof spec.abs === 'number' && Number.isFinite(spec.abs)) return Math.abs(spec.abs);
      if (typeof spec.rel === 'number' && Number.isFinite(spec.rel)) return Math.abs(p[1]) * Math.abs(spec.rel);
    }
    return 0;
  };
  const hasErr = (s) => s[1].some((p) => errOf(s, p) > 0);
  const errTagText = (s, ref) => {
    if (!hasErr(s)) return '';
    const spec = s[5];
    const kind = ref ? 'E1' : 'UQ';
    if (spec && typeof spec === 'object' && typeof spec.abs === 'number' && Number.isFinite(spec.abs) && spec.abs > 0) {
      return `±${fmt(spec.abs)} ${kind}`;
    }
    if (spec && typeof spec === 'object' && typeof spec.rel === 'number' && Number.isFinite(spec.rel) && spec.rel > 0) {
      return `±${+(spec.rel * 100).toFixed(1)}% ${kind}`;
    }
    if (typeof spec === 'number' && Number.isFinite(spec) && spec > 0) {
      return `±${+(spec * 100).toFixed(1)}% ${kind}`;
    }
    return `±${kind}`;
  };

  const refMarker = (cx, cy, col, dash, sz) => {
    const x = cx.toFixed(1), y = cy.toFixed(1);
    if (dash === 1) {
      const d = sz + 0.7;
      return `<polygon points="${x},${(cy - d).toFixed(1)} ${(cx + d).toFixed(1)},${y} ${x},${(cy + d).toFixed(1)} ${(cx - d).toFixed(1)},${y}" fill="var(--bg)" stroke="${col}" stroke-width="2.2"/>`;
    }
    if (dash === 2) {
      const s = sz * 1.68;
      return `<rect x="${(cx - s / 2).toFixed(1)}" y="${(cy - s / 2).toFixed(1)}" width="${s.toFixed(1)}" height="${s.toFixed(1)}" fill="var(--bg)" stroke="${col}" stroke-width="2.2"/>`;
    }
    return `<circle cx="${x}" cy="${y}" r="${sz}" fill="var(--bg)" stroke="${col}" stroke-width="2.3"/>`;
  };

  const swatchSvg = (col, dash, ref, hasDot) => {
    const da = DASH[dash || 0];
    const daAttr = da ? ` stroke-dasharray="${da}"` : '';
    let inner = '';
    if (ref) {
      inner += `<line x1="1" x2="27" y1="7" y2="7" stroke="${col}" stroke-width="6.5" stroke-opacity="0.16" stroke-linecap="round"/>`;
      inner += `<line x1="1" x2="27" y1="7" y2="7" stroke="${col}" stroke-width="2.6"${daAttr}/>`;
      if (hasDot) inner += refMarker(14, 7, col, dash || 0, 4.2);
    } else {
      inner += `<line x1="1" x2="27" y1="7" y2="7" stroke="${col}" stroke-width="2"${daAttr}/>`;
      if (hasDot) inner += `<circle cx="14" cy="7" r="3" fill="${col}"/>`;
    }
    return `<svg class="k-swatch" viewBox="0 0 28 14" aria-hidden="true">${inner}</svg>`;
  };

  for (const [id, d] of Object.entries(DATA)) {
    const svg = document.getElementById(id);
    if (!svg) continue;
    const tip = svg.nextElementSibling;
    const allPts = d.s.flatMap((s) => s[1].map((p) => ({ x: p[0], y: p[1], e: errOf(s, p) })));
    const x0 = Math.min(...allPts.map((p) => p.x));
    const x1 = Math.max(...allPts.map((p) => p.x));
    const rawMin = Math.min(...allPts.map((p) => p.y - p.e));
    const rawMax = Math.max(...allPts.map((p) => p.y + p.e));
    const y0 = rawMin < 0 ? rawMin * 1.08 : 0;
    const ym = Math.max(rawMax * 1.08, y0 + 1e-6);
    const step = nice(ym - y0, 5);
    const xs = nice(x1 - x0 || 1, 5);
    const yTicks = [];
    for (let v = Math.ceil(y0 / step - 1e-9) * step; v <= ym + 1e-9; v += step) yTicks.push(v);
    const l = Math.max(36, Math.max(...yTicks.map((v) => String(fmt(v)).length)) * 7 + 14);

    // Order legend items with reference curves grouped first so the target is obvious
    const indexed = d.s.map((s, i) => ({ s, i, ref: isRef(s) }));
    const refs = indexed.filter((x) => x.ref);
    const solvers = indexed.filter((x) => !x.ref);

    const keyEl = document.getElementById(id + 'k');
    if (keyEl) {
      keyEl.innerHTML = [...refs, ...solvers]
        .map(({ s, i, ref }) => {
          const col = C[s[2] ?? i];
          const dash = s[3] || 0;
          const hasDot = Boolean(d.dot || s[1].length === 1);
          const tag = ref ? '<span class="k-tag">ref</span>' : '';
          const eTxt = errTagText(s, ref);
          const eTag = eTxt ? `<span class="k-tag" title="95% uncertainty bar">${eTxt}</span>` : '';
          return `<span class="k-item${ref ? ' k-ref' : ''}">${swatchSvg(col, dash, ref, hasDot)}<span>${s[0]}</span>${tag}${eTag}</span>`;
        })
        .join('');
    }
    const tblEl = document.getElementById(id + 't');
    if (tblEl) {
      tblEl.innerHTML = d.s
        .map((s) => {
          const showErr = hasErr(s);
          const colHdr = showErr ? `${s[0]} (${isRef(s) ? '±E1' : '±UQ'})` : s[0];
          return `<table><thead><tr><th>${d.x}</th><th>${colHdr}</th></tr></thead><tbody>${s[1]
            .map((p) => {
              const e = errOf(s, p);
              const val = showErr && e > 0 ? `${p[1]} ± ${fmt(e)}` : `${p[1]}`;
              return `<tr><td>${p[0]}</td><td>${val}</td></tr>`;
            })
            .join('')}</tbody></table>`;
        })
        .join('');
    }

    let X, Y, W;
    const H = 280, r = 12, t = 10, b = 40;
    const draw = () => {
      W = svg.clientWidth || 420;
      X = (v) => l + (x1 === x0 ? 0.5 : (v - x0) / (x1 - x0)) * (W - l - r);
      Y = (v) => H - b - ((v - y0) / (ym - y0)) * (H - t - b);
      let o = '';
      for (const v of yTicks) {
        const z = Math.abs(v) < 1e-9 && y0 < 0;
        o += `<line x1="${l}" x2="${W - r}" y1="${Y(v)}" y2="${Y(v)}" stroke="${z ? 'var(--mut)' : 'var(--line)'}"${z ? ' stroke-opacity="0.6"' : ''}/><text x="${l - 6}" y="${Y(v) + 4}" text-anchor="end" font-size="12" fill="var(--mut)">${fmt(v)}</text>`;
      }
      for (let v = Math.ceil(x0 / xs - 1e-9) * xs; v <= x1 + 1e-9; v += xs) {
        o += `<text x="${X(v)}" y="${H - 22}" text-anchor="middle" font-size="12" fill="var(--mut)">${fmt(v)}</text>`;
      }
      o += `<text x="${(l + W - r) / 2}" y="${H - 4}" text-anchor="middle" font-size="13" fill="var(--mut)">${d.x}</text>`;

      const pathD = (pts) => pts.map((p, k) => (k ? 'L' : 'M') + X(p[0]).toFixed(1) + ' ' + Y(p[1]).toFixed(1)).join('');
      const drawWhiskers = (s, col, opacity) => {
        if (!hasErr(s)) return '';
        let w = '';
        const cap = 4;
        for (const p of s[1]) {
          const e = errOf(s, p);
          if (e <= 0) continue;
          const cx = X(p[0]);
          const yHi = Y(p[1] + e);
          const yLo = Y(p[1] - e);
          if (Math.abs(yLo - yHi) < 1.5) continue;
          const xs1 = (cx - cap).toFixed(1), xs2 = (cx + cap).toFixed(1), xcs = cx.toFixed(1);
          w += `<line x1="${xcs}" x2="${xcs}" y1="${yHi.toFixed(1)}" y2="${yLo.toFixed(1)}" stroke="${col}" stroke-width="1.4" stroke-opacity="${opacity}"/>`;
          w += `<line x1="${xs1}" x2="${xs2}" y1="${yHi.toFixed(1)}" y2="${yHi.toFixed(1)}" stroke="${col}" stroke-width="1.4" stroke-opacity="${opacity}"/>`;
          w += `<line x1="${xs1}" x2="${xs2}" y1="${yLo.toFixed(1)}" y2="${yLo.toFixed(1)}" stroke="${col}" stroke-width="1.4" stroke-opacity="${opacity}"/>`;
        }
        return w;
      };

      // Pass 1: Reference / tank / EFD curves (soft halo ribbon + bold high-contrast stroke + E1 whiskers + hollow markers)
      // Drawn first so coincident solver dots sit cleanly inside the hollow reference ring ("bull's-eye")
      // while the wider bold stroke + halo remains unmistakably visible even under exact matches.
      for (const { s, i } of refs) {
        const col = C[s[2] ?? i];
        const dash = s[3] || 0;
        const da = DASH[dash];
        const daAttr = da ? ` stroke-dasharray="${da}"` : '';
        if (s[1].length > 1) {
          const pd = pathD(s[1]);
          o += `<path d="${pd}" fill="none" stroke="${col}" stroke-width="8" stroke-opacity="0.15" stroke-linejoin="round" stroke-linecap="round"/>`;
          o += `<path d="${pd}" fill="none" stroke="${col}" stroke-width="3.4" stroke-linejoin="round" stroke-linecap="round"${daAttr}/>`;
        }
        o += drawWhiskers(s, col, '0.72');
        if (d.dot || s[1].length === 1) {
          o += s[1].map((p) => refMarker(X(p[0]), Y(p[1]), col, dash, s[1].length === 1 ? 6.2 : 5.6)).join('');
        }
      }

      // Pass 2: Solver curves (optional UQ bands/whiskers + crisp colored strokes + compact filled dots)
      for (const { s, i } of solvers) {
        const col = C[s[2] ?? i];
        const dash = s[3] || 0;
        const da = DASH[dash];
        const daAttr = da ? ` stroke-dasharray="${da}"` : '';
        o += drawWhiskers(s, col, '0.6');
        if (s[1].length > 1) {
          o += `<path d="${pathD(s[1])}" fill="none" stroke="${col}" stroke-width="1.8" stroke-linejoin="round"${daAttr}/>`;
        }
        if (d.dot || s[1].length === 1) {
          o += s[1]
            .map(
              (p) =>
                `<circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="${s[1].length === 1 ? 4.4 : 3.0}" fill="${col}" stroke="var(--bg)" stroke-width="1.2"/>`
            )
            .join('');
        }
      }

      svg.innerHTML = o + '<line class="c" y1="10" y2="240" stroke="var(--mut)" visibility="hidden"/>';
    };

    draw();
    if (typeof ResizeObserver !== 'undefined') {
      const ro = new ResizeObserver(draw);
      ro.observe(svg);
    }
    svg.addEventListener('pointermove', (e) => {
      const px = e.clientX - svg.getBoundingClientRect().left;
      const xv = x0 + ((px - l) / (W - l - r)) * (x1 - x0);
      const x = near(d.s[0][1], xv)[0];
      const c = svg.querySelector('.c');
      c.setAttribute('x1', X(x));
      c.setAttribute('x2', X(x));
      c.setAttribute('visibility', 'visible');
      if (tip) {
        tip.hidden = false;
        const fmtRow = ({ s, i, ref }) => {
          const p = near(s[1], x);
          const col = C[s[2] ?? i];
          const eVal = errOf(s, p);
          const eTxt = eVal > 0 ? ` ± ${fmt(eVal)}` : '';
          const off = Math.abs(p[0] - x) > 0.03 * (x1 - x0 || 1) ? ` (at ${p[0]})` : '';
          return `<div class="tip-row${ref ? ' is-ref' : ''}"><span class="tip-dot${ref ? ' is-ref' : ''}" style="background:${col};border-color:${col}"></span><span>${s[0]}: <b>${p[1]}</b>${eTxt}${off}</span></div>`;
        };
        const sep = refs.length && solvers.length ? '<div class="tip-sep"></div>' : '';
        tip.innerHTML = `<div class="tip-hd">${d.x}: ${x}</div>${refs.map(fmtRow).join('')}${sep}${solvers.map(fmtRow).join('')}`;
        tip.style.left = Math.min(W - tip.offsetWidth - 4, Math.max(0, X(x) + 10)) + 'px';
      }
    });
    svg.addEventListener('pointerleave', () => {
      if (tip) tip.hidden = true;
      const c = svg.querySelector('.c');
      if (c) c.setAttribute('visibility', 'hidden');
    });
  }

  // 2. Auto-pause off-screen looping videos so multiple decoders never burn battery in the background
  if (typeof IntersectionObserver !== 'undefined' && typeof document.querySelectorAll === 'function') {
    const vids = document.querySelectorAll('video[autoplay]');
    if (vids.length) {
      const io = new IntersectionObserver(
        (entries) => {
          for (const ent of entries) {
            const v = ent.target;
            if (ent.isIntersecting) {
              v.play().catch(() => {});
            } else {
              v.pause();
            }
          }
        },
        { threshold: 0.15 }
      );
      vids.forEach((v) => io.observe(v));
    }
  }
})();
