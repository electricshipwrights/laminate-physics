import type {
  MorphApi,
  SdfHydroCase,
  SdfTraceSeries,
  SdfTransportSnapshot,
  ViewContext,
} from "@morphable/sdk";
import type { Document as HydroCaseDoc } from "@morphable/kinds/user/laminate/hydro-case";

function cssVar(name: string, fallback: string): string {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

function oscRms(vals: number[]): number {
  if (vals.length < 2) return 0;
  // Measure oscillation RMS around the mean (excluding steady foil flight lift offset)
  const start = Math.floor(vals.length * 0.2);
  let mean = 0;
  const n = vals.length - start;
  for (let i = start; i < vals.length; i++) mean += vals[i];
  mean /= Math.max(1, n);
  let sum = 0;
  for (let i = start; i < vals.length; i++) {
    const d = vals[i] - mean;
    sum += d * d;
  }
  return Math.sqrt(sum / Math.max(1, n));
}

function interpArray(xs: number[], ys: number[], x: number): number {
  if (!xs.length) return 0;
  if (x <= xs[0]) return ys[0];
  if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
  for (let i = 0; i < xs.length - 1; i++) {
    if (x >= xs[i] && x <= xs[i + 1]) {
      const f = (x - xs[i]) / Math.max(xs[i + 1] - xs[i], 1e-6);
      return ys[i] + f * (ys[i + 1] - ys[i]);
    }
  }
  return ys[ys.length - 1];
}

export async function mount(
  root: HTMLElement,
  morph: MorphApi,
  ctx: ViewContext,
): Promise<(() => void) | void> {
  const docId = ctx.documentId;
  if (!docId) {
    root.textContent = "Open a Hydro Case to view A/B comparisons.";
    return;
  }

  root.style.cssText =
    "display:flex;flex-direction:column;height:100%;width:100%;box-sizing:border-box;padding:8px 10px;gap:6px;overflow:hidden;font-family:var(--font-sans,system-ui,sans-serif);";

  const header = document.createElement("div");
  header.style.cssText =
    "display:flex;align-items:center;justify-content:space-between;gap:8px;flex-shrink:0;font-size:12px;flex-wrap:wrap;";

  const leftWrap = document.createElement("div");
  leftWrap.style.cssText = "display:flex;align-items:center;gap:8px;";

  const titleEl = document.createElement("span");
  titleEl.style.cssText = "font-weight:600;";

  const metricSelect = document.createElement("select");
  metricSelect.style.cssText =
    "font-size:11px;padding:2px 6px;border-radius:4px;border:1px solid var(--color-border);background:var(--color-bg-2);color:var(--color-fg);";
  for (const [val, lbl] of [
    ["heave", "Heave (mm)"],
    ["pitch", "Pitch (°)"],
    ["roll", "Roll (°)"],
  ]) {
    const opt = document.createElement("option");
    opt.value = val;
    opt.textContent = lbl;
    metricSelect.append(opt);
  }

  const openSplitBtn = document.createElement("button");
  openSplitBtn.textContent = "Open Split 3D";
  openSplitBtn.style.cssText =
    "font-size:11px;padding:2px 8px;border-radius:4px;border:1px solid var(--color-border);background:var(--color-bg-2);color:var(--color-fg);cursor:pointer;";
  openSplitBtn.addEventListener("click", () => {
    void morph.commands.execute("hydro.compare.openSplit");
  });

  leftWrap.append(titleEl, metricSelect, openSplitBtn);

  const deltaBadge = document.createElement("span");
  deltaBadge.style.cssText =
    "font-family:var(--font-mono,ui-monospace,monospace);font-size:11px;color:var(--color-success);font-weight:600;";

  header.append(leftWrap, deltaBadge);

  const canvasWrap = document.createElement("div");
  canvasWrap.style.cssText =
    "position:relative;flex:1;min-height:80px;border:1px solid var(--color-border);border-radius:6px;overflow:hidden;background:var(--color-bg-1);";
  const canvas = document.createElement("canvas");
  canvas.style.cssText = "display:block;width:100%;height:100%;";
  canvasWrap.append(canvas);
  root.append(header, canvasWrap);

  let doc = await morph.documents.get<HydroCaseDoc>(docId);
  let transport: SdfTransportSnapshot = await morph.ext.sdfRaymarch.getTransport();
  let caseA: SdfHydroCase | null = null;
  let caseB: SdfHydroCase | null = null;
  let seriesA: SdfTraceSeries | null = null;
  let seriesB: SdfTraceSeries | null = null;
  let loadedKey = "";
  let transientMetric: "heave" | "pitch" | "roll" = "heave";

  async function loadPair(primaryId: string, overrideId: string): Promise<void> {
    const cA = await morph.ext.sdfRaymarch.caseInfo(primaryId);
    const partnerId = overrideId || cA.compareWith || "";
    const key = `${primaryId}::${partnerId}`;
    if (key === loadedKey) return;
    loadedKey = key;
    caseA = cA;
    if (!partnerId) {
      caseB = null;
      seriesA = null;
      seriesB = null;
      titleEl.textContent = `${cA.shortTitle} (no default A/B pair — pick a Partner in A/B Partner 3D)`;
      deltaBadge.textContent = "";
      metricSelect.style.display = "none";
      draw();
      return;
    }

    titleEl.textContent = "Loading A/B comparison…";
    const [cB, sA, sB] = await Promise.all([
      morph.ext.sdfRaymarch.caseInfo(partnerId),
      morph.ext.sdfRaymarch.traceSeries(primaryId),
      morph.ext.sdfRaymarch.traceSeries(partnerId),
    ]);
    if (loadedKey !== key) return;
    caseB = cB;
    seriesA = sA;
    seriesB = sB;
    titleEl.textContent = `${cA.shortTitle} vs ${cB.shortTitle}`;
    const isSweepPair = Boolean(sA.isSpeedSweep && sB.isSpeedSweep);
    const isRudderPair = Boolean(
      (sA.rudderPolar && sA.rudderPolar.length > 1) ||
        (sB.rudderPolar && sB.rudderPolar.length > 1),
    );
    metricSelect.style.display = isSweepPair || isRudderPair ? "none" : "";
    draw();
  }

  function draw(): void {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(200, Math.round(rect.width * dpr));
    const h = Math.max(80, Math.round(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    const g = canvas.getContext("2d");
    if (!g) return;
    g.clearRect(0, 0, w, h);

    const bg = cssVar("--color-bg-1", "#ffffff");
    const fg = cssVar("--color-fg", "#0f172a");
    const muted = cssVar("--color-fg-secondary", "#64748b");
    const border = cssVar("--color-border", "#e2e8f0");
    const c1 = cssVar("--color-series-1", "#0284c7");
    const c2 = cssVar("--color-series-2", "#c2410c");
    const ok = cssVar("--color-success", "#059669");

    g.fillStyle = bg;
    g.fillRect(0, 0, w, h);

    if (!caseA || !caseB || !seriesA || !seriesB) {
      g.fillStyle = muted;
      g.font = `${12 * dpr}px sans-serif`;
      g.fillText(
        "Select any paired A/B case (Nootka Bulb, Larry T-Foil, Nootka HW/VOF, or VP1304 Rudder) to overlay curves.",
        16 * dpr,
        h / 2,
      );
      return;
    }

    const ml = 50 * dpr;
    const mr = 14 * dpr;
    const mt = 24 * dpr;
    const mb = 22 * dpr;
    const pw = Math.max(10, w - ml - mr);
    const ph = Math.max(10, h - mt - mb);

    // Case 1: Speed-sweep drag comparison (e.g., Baseline Nootka vs @grad Bulb)
    if (seriesA.isSpeedSweep && seriesB.isSpeedSweep && seriesA.speedSweep && seriesB.speedSweep) {
      const ptsA = seriesA.speedSweep.points;
      const ptsB = seriesB.speedSweep.points;
      const xsA = ptsA.map((p) => p.speedMps);
      const xsB = ptsB.map((p) => p.speedMps);
      const rtA = ptsA.map((p) => p.rtN / 1000);
      const rtB = ptsB.map((p) => p.rtN / 1000);
      const xMin = Math.min(xsA[0], xsB[0]);
      const xMax = Math.max(xsA[xsA.length - 1], xsB[xsB.length - 1]);
      const yMin = 0;
      const yMax = Math.max(...rtA, ...rtB) * 1.15;

      const xToPx = (x: number) => ml + ((x - xMin) / Math.max(xMax - xMin, 1e-6)) * pw;
      const yToPx = (y: number) => mt + ph * (1 - (y - yMin) / Math.max(yMax - yMin, 1e-6));

      // Grid
      g.font = `${10 * dpr}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      g.textAlign = "right";
      g.textBaseline = "middle";
      for (let i = 0; i <= 4; i++) {
        const v = yMin + (i / 4) * (yMax - yMin);
        const py = yToPx(v);
        g.strokeStyle = border;
        g.lineWidth = 1 * dpr;
        g.beginPath();
        g.moveTo(ml, py);
        g.lineTo(ml + pw, py);
        g.stroke();
        g.fillStyle = muted;
        g.fillText(`${v.toFixed(1)} kN`, ml - 6 * dpr, py);
      }

      // Shaded drag savings area between A and B
      const commonXs = xsA.filter((u) => u >= xsB[0] && u <= xsB[xsB.length - 1]);
      if (commonXs.length >= 2) {
        g.fillStyle = ok;
        g.globalAlpha = 0.14;
        g.beginPath();
        commonXs.forEach((u, i) => {
          const px = xToPx(u);
          const py = yToPx(interpArray(xsA, rtA, u));
          if (i === 0) g.moveTo(px, py);
          else g.lineTo(px, py);
        });
        for (let i = commonXs.length - 1; i >= 0; i--) {
          const u = commonXs[i];
          g.lineTo(xToPx(u), yToPx(interpArray(xsB, rtB, u)));
        }
        g.closePath();
        g.fill();
        g.globalAlpha = 1.0;
      }

      // Curve A (solid) & Curve B (dashed)
      const drawLine = (xs: number[], ys: number[], color: string, dashed: boolean) => {
        g.strokeStyle = color;
        g.lineWidth = 2.2 * dpr;
        g.setLineDash(dashed ? [6 * dpr, 4 * dpr] : []);
        g.beginPath();
        xs.forEach((x, i) => {
          const px = xToPx(x);
          const py = yToPx(ys[i]);
          if (i === 0) g.moveTo(px, py);
          else g.lineTo(px, py);
        });
        g.stroke();
        g.setLineDash([]);
        g.fillStyle = color;
        xs.forEach((x, i) => {
          g.beginPath();
          g.arc(xToPx(x), yToPx(ys[i]), 3 * dpr, 0, Math.PI * 2);
          g.fill();
        });
      };

      drawLine(xsA, rtA, c1, false);
      drawLine(xsB, rtB, c2, true);

      // X ticks
      g.textAlign = "center";
      g.textBaseline = "top";
      g.fillStyle = muted;
      for (const u of xsA) {
        g.fillText(`${u.toFixed(0)} m/s`, xToPx(u), mt + ph + 5 * dpr);
      }

      // Legend
      g.textAlign = "left";
      g.textBaseline = "middle";
      const lblA = `${caseA.shortTitle} RT`;
      g.fillStyle = c1;
      g.fillRect(ml, 9 * dpr, 10 * dpr, 3 * dpr);
      g.fillText(lblA, ml + 14 * dpr, 10.5 * dpr);
      const off2 = ml + 14 * dpr + g.measureText(lblA).width + 16 * dpr;
      g.fillStyle = c2;
      g.fillRect(off2, 9 * dpr, 10 * dpr, 3 * dpr);
      g.fillText(`${caseB.shortTitle} RT`, off2 + 14 * dpr, 10.5 * dpr);

      // Active speed vertical cursor & live delta
      const uCur = Math.max(xMin, Math.min(xMax, doc.wakeSpeedMps));
      const cx = xToPx(uCur);
      g.strokeStyle = fg;
      g.lineWidth = 1.5 * dpr;
      g.beginPath();
      g.moveTo(cx, mt);
      g.lineTo(cx, mt + ph);
      g.stroke();

      const vA = interpArray(xsA, rtA, uCur);
      const vB = interpArray(xsB, rtB, uCur);
      const diffPct = vB > 1e-6 ? ((vA - vB) / vB) * 100 : 0;
      const diffKw = (vA - vB) * uCur;
      deltaBadge.textContent =
        `At ${uCur.toFixed(1)} m/s: ${vA.toFixed(2)} vs ${vB.toFixed(2)} kN (${diffPct >= 0 ? "+" : ""}${diffPct.toFixed(1)}% · ${diffKw >= 0 ? "+" : ""}${diffKw.toFixed(1)} kW)`;
      return;
    }

    // Case 2: Rudder CFD Polar pair (VP1304)
    const polar =
      (seriesA.rudderPolar && seriesA.rudderPolar.length > 1 ? seriesA.rudderPolar : null) ??
      (seriesB.rudderPolar && seriesB.rudderPolar.length > 1 ? seriesB.rudderPolar : null);
    if (polar) {
      const xs = polar.map((p) => p.helmDeg);
      const fy = polar.map((p) => p.fyN);
      const fx = polar.map((p) => p.fxN);
      const xMin = 0;
      const xMax = xs[xs.length - 1];
      const yMin = 0;
      const yMax = Math.max(...fy, ...fx) * 1.15;
      const xToPx = (x: number) => ml + ((x - xMin) / Math.max(xMax - xMin, 1e-6)) * pw;
      const yToPx = (y: number) => mt + ph * (1 - (y - yMin) / Math.max(yMax - yMin, 1e-6));

      g.font = `${10 * dpr}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      g.textAlign = "right";
      g.textBaseline = "middle";
      for (let i = 0; i <= 4; i++) {
        const v = (i / 4) * yMax;
        const py = yToPx(v);
        g.strokeStyle = border;
        g.beginPath();
        g.moveTo(ml, py);
        g.lineTo(ml + pw, py);
        g.stroke();
        g.fillStyle = muted;
        g.fillText(`${v.toFixed(0)} N`, ml - 6 * dpr, py);
      }
      for (const [vals, color] of [
        [fy, c1],
        [fx, c2],
      ] as [number[], string][]) {
        g.strokeStyle = color;
        g.lineWidth = 2.2 * dpr;
        g.beginPath();
        xs.forEach((x, i) => {
          const px = xToPx(x);
          const py = yToPx(vals[i]);
          if (i === 0) g.moveTo(px, py);
          else g.lineTo(px, py);
        });
        g.stroke();
      }
      // Highlight 18° VOF CFD validation point
      const x18 = xToPx(18);
      g.strokeStyle = ok;
      g.setLineDash([4 * dpr, 3 * dpr]);
      g.beginPath();
      g.moveTo(x18, mt);
      g.lineTo(x18, mt + ph);
      g.stroke();
      g.setLineDash([]);
      // Live |helm| cursor
      const aHelm = Math.min(xMax, Math.abs(doc.helmDeg));
      g.strokeStyle = fg;
      g.lineWidth = 1.5 * dpr;
      g.beginPath();
      g.moveTo(xToPx(aHelm), mt);
      g.lineTo(xToPx(aHelm), mt + ph);
      g.stroke();

      g.textAlign = "center";
      g.textBaseline = "top";
      g.fillStyle = muted;
      xs.forEach((x) => g.fillText(`${x}°`, xToPx(x), mt + ph + 5 * dpr));
      g.textAlign = "left";
      g.textBaseline = "middle";
      g.fillStyle = c1;
      g.fillText("Side Force |Fy| (N)", ml, 10 * dpr);
      g.fillStyle = c2;
      g.fillText("Drag Fx (N)", ml + 140 * dpr, 10 * dpr);
      g.fillStyle = ok;
      g.fillText("18° 3D VOF CFD wake", ml + 230 * dpr, 10 * dpr);
      deltaBadge.textContent = `|Helm| ${aHelm.toFixed(0)}°: Fy ${interpArray(xs, fy, aHelm).toFixed(0)} N · Fx ${interpArray(xs, fx, aHelm).toFixed(0)} N`;
      return;
    }

    // Case 3: Transient 6-DOF waveform comparison (Larry Bare vs T-Foil, Nootka HW vs VOF)
    const pick = (s: SdfTraceSeries) =>
      transientMetric === "heave"
        ? s.heaveMm
        : transientMetric === "pitch"
          ? s.pitchDeg
          : s.rollDeg;
    const unit = transientMetric === "heave" ? "mm" : "°";
    const ysA = pick(seriesA);
    const ysB = pick(seriesB);
    const tMin = Math.min(seriesA.t0, seriesB.t0);
    const tMax = Math.max(seriesA.t0 + seriesA.duration, seriesB.t0 + seriesB.duration, tMin + 0.1);

    let yMin = Math.min(...ysA, ...ysB);
    let yMax = Math.max(...ysA, ...ysB);
    if (!Number.isFinite(yMin) || Math.abs(yMax - yMin) < 1e-6) {
      yMin = -1;
      yMax = 1;
    }
    const pad = 0.14 * (yMax - yMin);
    yMin -= pad;
    yMax += pad;

    const xToPx = (x: number) => ml + ((x - tMin) / Math.max(tMax - tMin, 1e-6)) * pw;
    const yToPx = (y: number) => mt + ph * (1 - (y - yMin) / Math.max(yMax - yMin, 1e-6));

    g.font = `${10 * dpr}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    g.textAlign = "right";
    g.textBaseline = "middle";
    for (let i = 0; i <= 4; i++) {
      const v = yMin + (i / 4) * (yMax - yMin);
      const py = yToPx(v);
      g.strokeStyle = border;
      g.lineWidth = 1 * dpr;
      g.beginPath();
      g.moveTo(ml, py);
      g.lineTo(ml + pw, py);
      g.stroke();
      g.fillStyle = muted;
      g.fillText(`${Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(1)}`, ml - 6 * dpr, py);
    }

    const drawSeries = (ts: number[], ys: number[], color: string, dashed: boolean) => {
      g.strokeStyle = color;
      g.lineWidth = 2 * dpr;
      g.setLineDash(dashed ? [5 * dpr, 3 * dpr] : []);
      g.beginPath();
      for (let i = 0; i < ts.length; i++) {
        const px = xToPx(ts[i]);
        const py = yToPx(ys[i]);
        if (i === 0) g.moveTo(px, py);
        else g.lineTo(px, py);
      }
      g.stroke();
      g.setLineDash([]);
    };

    drawSeries(seriesA.t, ysA, c1, false);
    drawSeries(seriesB.t, ysB, c2, true);

    // X labels
    g.textAlign = "center";
    g.textBaseline = "top";
    g.fillStyle = muted;
    for (let i = 0; i <= 5; i++) {
      const tv = tMin + (i / 5) * (tMax - tMin);
      g.fillText(`${tv.toFixed(1)}s`, xToPx(tv), mt + ph + 5 * dpr);
    }

    // Legend
    g.textAlign = "left";
    g.textBaseline = "middle";
    g.fillStyle = c1;
    g.fillRect(ml, 9 * dpr, 10 * dpr, 3 * dpr);
    g.fillText(caseA.shortTitle, ml + 14 * dpr, 10.5 * dpr);
    const off2 = ml + 14 * dpr + g.measureText(caseA.shortTitle).width + 16 * dpr;
    g.fillStyle = c2;
    g.fillRect(off2, 9 * dpr, 10 * dpr, 3 * dpr);
    g.fillText(caseB.shortTitle, off2 + 14 * dpr, 10.5 * dpr);

    // Playhead
    const cx = xToPx(Math.max(tMin, Math.min(tMax, transport.simTime)));
    g.strokeStyle = fg;
    g.lineWidth = 1.5 * dpr;
    g.beginPath();
    g.moveTo(cx, mt);
    g.lineTo(cx, mt + ph);
    g.stroke();

    const rA = oscRms(ysA);
    const rB = oscRms(ysB);
    const diffPct = rB > 1e-6 ? ((rA - rB) / rB) * 100 : 0;
    deltaBadge.textContent =
      `Osc. RMS ${transientMetric}: ${rA.toFixed(1)} vs ${rB.toFixed(1)} ${unit} (${diffPct >= 0 ? "+" : ""}${diffPct.toFixed(0)}%)`;
  }

  metricSelect.addEventListener("change", () => {
    transientMetric = metricSelect.value as "heave" | "pitch" | "roll";
    draw();
  });

  const ro = new ResizeObserver(() => draw());
  ro.observe(canvasWrap);

  const themeDisp = ctx.onThemeChange(() => draw());
  const docDisp = morph.documents.onChange<HydroCaseDoc>(docId, (nextDoc) => {
    doc = nextDoc;
    void loadPair(doc.caseId, doc.compareOverrideId);
    draw();
  });
  const transportDisp = await morph.ext.sdfRaymarch.onTransportChange((snap) => {
    transport = snap;
    draw();
  });

  await loadPair(doc.caseId, doc.compareOverrideId);

  return () => {
    ro.disconnect();
    themeDisp.dispose();
    docDisp.dispose();
    transportDisp.dispose();
  };
}
