import type {
  MorphApi,
  SdfTraceSeries,
  SdfTransportSnapshot,
  ViewContext,
} from "@morphable/sdk";
import type { Document as HydroCaseDoc } from "@morphable/kinds/user/laminate/hydro-case";

function cssVar(name: string, fallback: string): string {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

export async function mount(
  root: HTMLElement,
  morph: MorphApi,
  ctx: ViewContext,
): Promise<(() => void) | void> {
  const docId = ctx.documentId;
  if (!docId) {
    root.textContent = "Open a Hydro Case to view telemetry.";
    return;
  }

  root.style.cssText =
    "display:flex;flex-direction:column;height:100%;width:100%;box-sizing:border-box;padding:8px 10px;gap:6px;overflow:hidden;font-family:var(--font-sans,system-ui,sans-serif);";

  const header = document.createElement("div");
  header.style.cssText =
    "display:flex;align-items:center;justify-content:space-between;gap:8px;flex-shrink:0;font-size:12px;";

  const leftWrap = document.createElement("div");
  leftWrap.style.cssText = "display:flex;align-items:center;gap:8px;min-width:0;";

  const titleEl = document.createElement("span");
  titleEl.style.cssText = "font-weight:600;white-space:nowrap;";

  const selectEl = document.createElement("select");
  selectEl.style.cssText =
    "font-size:11px;padding:2px 6px;border-radius:4px;border:1px solid var(--color-border);background:var(--color-bg-2);color:var(--color-fg);";
  for (const [val, lbl] of [
    ["angles", "Angles (Roll / Pitch / Yaw)"],
    ["translation", "Translation (Heave / Surge / Sway)"],
    ["forces", "Forces (Fx / Fz)"],
  ]) {
    const opt = document.createElement("option");
    opt.value = val;
    opt.textContent = lbl;
    selectEl.append(opt);
  }
  leftWrap.append(titleEl, selectEl);

  const readoutEl = document.createElement("span");
  readoutEl.style.cssText =
    "font-family:var(--font-mono,ui-monospace,monospace);font-size:11px;color:var(--color-fg-secondary);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;";

  header.append(leftWrap, readoutEl);

  const canvasWrap = document.createElement("div");
  canvasWrap.style.cssText =
    "position:relative;flex:1;min-height:80px;border:1px solid var(--color-border);border-radius:6px;overflow:hidden;background:var(--color-bg-1);";

  const canvas = document.createElement("canvas");
  canvas.style.cssText = "display:block;width:100%;height:100%;cursor:crosshair;";
  canvasWrap.append(canvas);
  root.append(header, canvasWrap);

  let currentDoc = await morph.documents.get<HydroCaseDoc>(docId);
  let series: SdfTraceSeries | null = null;
  let transport: SdfTransportSnapshot = await morph.ext.sdfRaymarch.getTransport();
  let loadedCaseId = "";
  let dragging = false;

  async function ensureSeries(caseId: string): Promise<void> {
    if (loadedCaseId === caseId && series) return;
    loadedCaseId = caseId;
    titleEl.textContent = "Loading telemetry…";
    try {
      const [c, s] = await Promise.all([
        morph.ext.sdfRaymarch.caseInfo(caseId),
        morph.ext.sdfRaymarch.traceSeries(caseId),
      ]);
      if (loadedCaseId !== caseId) return;
      series = s;
      titleEl.textContent = s.isSpeedSweep
        ? `${c.shortTitle} · Drag Curve (3–${s.speedSweep?.points[s.speedSweep.points.length - 1]?.speedMps ?? 8} m/s)`
        : s.rudderPolar && s.rudderPolar.length > 1
          ? `${c.shortTitle} · 3D k-ω SST Rudder Polar`
          : `${c.shortTitle} · 6-DOF Telemetry`;
      selectEl.style.display =
        s.isSpeedSweep || (s.rudderPolar && s.rudderPolar.length > 1) ? "none" : "";
      selectEl.value = currentDoc.plotSeries ?? "forces";
      draw();
    } catch (err) {
      titleEl.textContent = `Error: ${err instanceof Error ? err.message : String(err)}`;
    }
  }

  function getPlotRange(): { xMin: number; xMax: number; mode: "sweep" | "rudder" | "time" } {
    if (series?.isSpeedSweep && series.speedSweep) {
      const pts = series.speedSweep.points;
      return { xMin: pts[0].speedMps, xMax: pts[pts.length - 1].speedMps, mode: "sweep" };
    }
    if (series?.rudderPolar && series.rudderPolar.length > 1) {
      return { xMin: -30, xMax: 30, mode: "rudder" };
    }
    const t0 = series?.t0 ?? 0;
    const dur = Math.max(series?.duration ?? 1, 1e-4);
    return { xMin: t0, xMax: t0 + dur, mode: "time" };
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
    const c3 = cssVar("--color-series-3", "#059669");

    g.fillStyle = bg;
    g.fillRect(0, 0, w, h);

    if (!series) return;

    const { xMin, xMax, mode } = getPlotRange();
    const xSpan = Math.max(xMax - xMin, 1e-6);

    let xs: number[] = [];
    let curves: { label: string; color: string; vals: number[]; unit: string }[] = [];

    if (mode === "sweep" && series.speedSweep) {
      const pts = series.speedSweep.points;
      xs = pts.map((p) => p.speedMps);
      curves = [
        { label: "Total RT (kN)", color: c1, vals: pts.map((p) => p.rtN / 1000), unit: "kN" },
        { label: "Wave Rw (kN)", color: c2, vals: pts.map((p) => p.rwN / 1000), unit: "kN" },
        { label: "Power PE (×0.1 kW)", color: c3, vals: pts.map((p) => p.peKw / 10), unit: "kW" },
      ];
    } else if (mode === "rudder" && series.rudderPolar) {
      // Mirror 0..30 polar to -30..+30 for live rudder steering feedback
      const pos = series.rudderPolar;
      const neg = [...pos]
        .slice(1)
        .reverse()
        .map((p) => ({
          helmDeg: -p.helmDeg,
          fyN: -p.fyN,
          fxN: p.fxN,
        }));
      const full = [...neg, ...pos];
      xs = full.map((p) => p.helmDeg);
      curves = [
        { label: "Side Force Fy (N)", color: c1, vals: full.map((p) => p.fyN), unit: "N" },
        { label: "Drag Fx (N)", color: c2, vals: full.map((p) => p.fxN), unit: "N" },
      ];
    } else if (series.frameCount >= 2) {
      xs = series.t;
      const kind = currentDoc.plotSeries ?? "forces";
      if (kind === "translation") {
        curves = [{ label: "Heave (mm)", color: c2, vals: series.heaveMm, unit: "mm" }];
        if (series.hasHoriz) {
          curves.push(
            { label: "Surge (mm)", color: c1, vals: series.surgeMm, unit: "mm" },
            { label: "Sway (mm)", color: c3, vals: series.swayMm, unit: "mm" },
          );
        }
      } else if (kind === "forces") {
        curves = [
          { label: "Fx (N)", color: c1, vals: series.fxN, unit: "N" },
          { label: "Fz (N)", color: c2, vals: series.fzN, unit: "N" },
        ];
      } else {
        curves = [
          { label: "Pitch (°)", color: c2, vals: series.pitchDeg, unit: "°" },
          { label: "Roll (°)", color: c1, vals: series.rollDeg, unit: "°" },
        ];
        if (series.hasYaw) {
          curves.push({ label: "Yaw (°)", color: c3, vals: series.yawDeg, unit: "°" });
        }
      }
    } else {
      g.fillStyle = muted;
      g.font = `${12 * dpr}px sans-serif`;
      g.fillText("Single steady equilibrium frame — no time series.", 16 * dpr, h / 2);
      return;
    }

    let yMin = Infinity;
    let yMax = -Infinity;
    for (const c of curves) {
      for (const v of c.vals) {
        if (v < yMin) yMin = v;
        if (v > yMax) yMax = v;
      }
    }
    if (!Number.isFinite(yMin) || Math.abs(yMax - yMin) < 1e-6) {
      yMin = -1;
      yMax = 1;
    }
    const pad = 0.14 * (yMax - yMin);
    yMin -= pad;
    yMax += pad;

    const ml = 46 * dpr;
    const mr = 14 * dpr;
    const mt = 22 * dpr;
    const mb = 22 * dpr;
    const pw = Math.max(10, w - ml - mr);
    const ph = Math.max(10, h - mt - mb);

    const xToPx = (x: number) => ml + ((x - xMin) / xSpan) * pw;
    const yToPx = (y: number) => mt + ph * (1 - (y - yMin) / (yMax - yMin));

    // Horizontal gridlines & Y labels
    g.font = `${10 * dpr}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    g.textAlign = "right";
    g.textBaseline = "middle";
    const ticks = 4;
    for (let i = 0; i <= ticks; i++) {
      const f = i / ticks;
      const val = yMin + f * (yMax - yMin);
      const py = yToPx(val);
      g.strokeStyle = border;
      g.lineWidth = 1 * dpr;
      g.beginPath();
      g.moveTo(ml, py);
      g.lineTo(ml + pw, py);
      g.stroke();
      g.fillStyle = muted;
      g.fillText(Math.abs(val) >= 100 ? val.toFixed(0) : val.toFixed(1), ml - 6 * dpr, py);
    }

    // Zero line
    if (yMin < 0 && yMax > 0) {
      const zy = yToPx(0);
      g.strokeStyle = muted;
      g.globalAlpha = 0.45;
      g.lineWidth = 1 * dpr;
      g.beginPath();
      g.moveTo(ml, zy);
      g.lineTo(ml + pw, zy);
      g.stroke();
      g.globalAlpha = 1.0;
    }

    // X axis labels
    g.textAlign = "center";
    g.textBaseline = "top";
    g.fillStyle = muted;
    const xTicks = mode === "sweep" ? xs.length - 1 : 5;
    for (let i = 0; i <= Math.max(1, xTicks); i++) {
      const xv = xMin + (i / Math.max(1, xTicks)) * xSpan;
      const px = xToPx(xv);
      const lbl =
        mode === "sweep"
          ? `${xv.toFixed(0)} m/s`
          : mode === "rudder"
            ? `${xv > 0 ? "+" : ""}${xv.toFixed(0)}°`
            : `${xv.toFixed(1)}s`;
      g.fillText(lbl, px, mt + ph + 5 * dpr);
    }

    // Curves
    for (const c of curves) {
      g.strokeStyle = c.color;
      g.lineWidth = 2 * dpr;
      g.beginPath();
      for (let i = 0; i < xs.length; i++) {
        const px = xToPx(xs[i]);
        const py = yToPx(c.vals[i]);
        if (i === 0) g.moveTo(px, py);
        else g.lineTo(px, py);
      }
      g.stroke();

      if (xs.length <= 16) {
        g.fillStyle = c.color;
        for (let i = 0; i < xs.length; i++) {
          g.beginPath();
          g.arc(xToPx(xs[i]), yToPx(c.vals[i]), 3 * dpr, 0, Math.PI * 2);
          g.fill();
        }
      }
    }

    // Legend
    g.textAlign = "left";
    g.textBaseline = "middle";
    let lx = ml;
    for (const c of curves) {
      g.fillStyle = c.color;
      g.fillRect(lx, 8 * dpr, 10 * dpr, 3 * dpr);
      g.fillText(c.label, lx + 14 * dpr, 9.5 * dpr);
      lx += (c.label.length * 6.5 + 26) * dpr;
    }

    // Playhead cursor
    const curX =
      mode === "sweep"
        ? currentDoc.wakeSpeedMps
        : mode === "rudder"
          ? currentDoc.helmDeg
          : transport.simTime;
    const clampedX = Math.max(xMin, Math.min(xMax, curX));
    const cx = xToPx(clampedX);
    g.strokeStyle = fg;
    g.lineWidth = 1.5 * dpr;
    g.beginPath();
    g.moveTo(cx, mt);
    g.lineTo(cx, mt + ph);
    g.stroke();

    if (mode === "sweep") {
      readoutEl.textContent = `Click/drag to sweep · U = ${clampedX.toFixed(1)} m/s`;
    } else if (mode === "rudder") {
      readoutEl.textContent = `Click/drag to steer · Helm = ${clampedX > 0 ? "+" : ""}${clampedX.toFixed(0)}°`;
    } else {
      readoutEl.textContent = `Click/drag to scrub · t = ${clampedX.toFixed(2)} s`;
    }
  }

  async function scrubFromClientX(clientX: number, phase: "start" | "move" | "end"): Promise<void> {
    if (!series) return;
    const rect = canvas.getBoundingClientRect();
    const ml = 46;
    const mr = 14;
    const frac = Math.max(0, Math.min(1, (clientX - rect.left - ml) / Math.max(10, rect.width - ml - mr)));
    const { xMin, xMax, mode } = getPlotRange();
    const val = xMin + frac * (xMax - xMin);

    if (mode === "sweep") {
      const snapped = Math.round(val * 10) / 10;
      await morph.ext.sdfRaymarch.setTransport({ wakeSpeedMps: snapped });
      await morph.documents.transact<HydroCaseDoc>(
        docId,
        "Scrub wake speed",
        (d) => {
          d.wakeSpeedMps = snapped;
        },
        { phase },
      );
    } else if (mode === "rudder") {
      const snapped = Math.round(val);
      await morph.ext.sdfRaymarch.setTransport({ helmDeg: snapped });
      await morph.documents.transact<HydroCaseDoc>(
        docId,
        "Scrub rudder helm",
        (d) => {
          d.helmDeg = snapped;
        },
        { phase },
      );
    } else {
      transport = await morph.ext.sdfRaymarch.setTransport({ playing: false, simTime: val });
      draw();
    }
  }

  canvas.addEventListener("pointerdown", (e) => {
    dragging = true;
    canvas.setPointerCapture(e.pointerId);
    void scrubFromClientX(e.clientX, "start");
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    void scrubFromClientX(e.clientX, "move");
  });
  const endScrub = (e: PointerEvent) => {
    if (!dragging) return;
    dragging = false;
    void scrubFromClientX(e.clientX, "end");
  };
  canvas.addEventListener("pointerup", endScrub);
  canvas.addEventListener("pointercancel", endScrub);

  selectEl.addEventListener("change", () => {
    const next = selectEl.value as HydroCaseDoc["plotSeries"];
    void morph.documents.transact<HydroCaseDoc>(docId, "Switch telemetry series", (d) => {
      d.plotSeries = next;
    });
  });

  const ro = new ResizeObserver(() => draw());
  ro.observe(canvasWrap);

  const themeDisp = ctx.onThemeChange(() => draw());
  const docDisp = morph.documents.onChange<HydroCaseDoc>(docId, (doc) => {
    currentDoc = doc;
    if (doc.caseId !== loadedCaseId) {
      void ensureSeries(doc.caseId);
    } else {
      selectEl.value = doc.plotSeries ?? "forces";
      draw();
    }
  });
  const transportDisp = await morph.ext.sdfRaymarch.onTransportChange((snap) => {
    transport = snap;
    draw();
  });

  await ensureSeries(currentDoc.caseId);

  return () => {
    ro.disconnect();
    themeDisp.dispose();
    docDisp.dispose();
    transportDisp.dispose();
  };
}
