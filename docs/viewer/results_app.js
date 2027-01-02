// Static WebGL2 HullWave, Hydrofoil & CFD results gallery controller for docs/results.html.
// Loads precomputed gzipped Format-v2 SDF bricks and 6DOF/wave traces from `results-data/manifest.json`
// and renders them live on the browser GPU via WebGLSdfRaymarcher (zero server required).

import {
  computeLocalBrickBounds,
  loadBrickFromUrl,
} from './sdf_brick.js?v=17';
import { WebGLSdfRaymarcher } from './raymarch_gl.js?v=18';
import {
  buildFoilRibbonTexData,
  loadTraceFromUrl,
  sampleTraceAtTime,
  traceDuration,
} from './trace_6dof.js?v=17';

const $ = (id) => document.getElementById(id);

const brickCache = new Map();
const traceCache = new Map();

const state = {
  manifest: null,
  activeFilter: 'all',
  activeCase: null,
  brick: null,
  trace: null,
  loadReqId: 0,
  // Playback
  playing: true,
  simTime: 0.0,
  speed: 1.0,
  interpolate: true,
  // Camera
  azimuthDeg: -132.0,
  elevationDeg: 24.0,
  distanceScale: 1.65,
  panOffset: [0, 0, 0],
  cameraMode: 'rest',
  // Render options
  mode: 'shaded',
  quality: 'auto',
  showWater: true,
  showFlowFx: true,
  showEnv: true,
  showLines: false,
  showFloor: false,
  waveAmpScale: 1.0,
  helmDeg: 18.0,
  wakeSpeedMps: 7.0,
  steadyMotion: true,
  envTravelDist: 0.0,
  demihullOffset: 0.0,
  // Side-by-side A/B split view
  splitMode: false,
  partnerCase: null,
  partnerBrick: null,
  partnerTrace: null,
  sliceAxis: 'y',
  sliceOffset: 0.0,
  dxCutcell: 0.04,
  // Plot
  plotSeries: 'forces',
  // Interaction & render loop
  dragging: false,
  dragMode: 'orbit',
  lastPtr: [0, 0],
  needsRender: true,
  settleTimer: null,
  settled: false,
  lastFrameMs: 0,
  fpsEma: 0,
};

let raymarcher = null;
let raymarcherB = null;

function fmtKB(bytes) {
  if (!Number.isFinite(bytes)) return '—';
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function showError(msg) {
  const el = $('errorBanner');
  if (!el) return;
  if (!msg) {
    el.hidden = true;
    el.textContent = '';
  } else {
    el.textContent = msg;
    el.hidden = false;
  }
}

function setLoading(loading, text = 'Loading SDF brick & wave field…') {
  const el = $('loadingOverlay');
  if (!el) return;
  el.hidden = !loading;
  const label = $('loadingLabel');
  if (label && text) label.textContent = text;
}

function isActivelyAnimating() {
  if (isSpeedSweepCase()) return state.steadyMotion && state.showEnv;
  return Boolean(state.playing && state.trace && state.trace.frames.length > 1);
}

function requestRender(markSettled = false) {
  state.needsRender = true;
  if (!markSettled) {
    state.settled = false;
    if (state.settleTimer) clearTimeout(state.settleTimer);
    if (!isActivelyAnimating() && state.quality === 'auto') {
      state.settleTimer = setTimeout(() => {
        state.settled = true;
        state.needsRender = true;
      }, 150);
    }
  }
}

function updateSliceControlsFromBrick() {
  if (!state.brick) return;
  const m = state.brick.meta;
  const { localMin, localMax } = computeLocalBrickBounds(m, state.demihullOffset);
  const hullScale = Math.max(
    localMax[0] - localMin[0],
    localMax[1] - localMin[1],
    localMax[2] - localMin[2],
    0.5,
  );
  const axIdx = state.sliceAxis === 'x' ? 0 : state.sliceAxis === 'y' ? 1 : 2;
  const sl = $('sliceOffSlider');
  sl.min = localMin[axIdx].toFixed(3);
  sl.max = localMax[axIdx].toFixed(3);
  sl.step = ((localMax[axIdx] - localMin[axIdx]) / 200).toFixed(4);
  state.sliceOffset = 0.5 * (localMin[axIdx] + localMax[axIdx]);
  sl.value = String(state.sliceOffset);
  $('sliceOffVal').textContent = `${state.sliceOffset.toFixed(2)} m`;

  const hRef = Math.min(m.spacing[0], m.spacing[1], m.spacing[2]);
  const dxMin = Math.max(hRef, 0.004 * hullScale);
  const dxMax = Math.max(0.06 * hullScale, dxMin * 4);
  state.dxCutcell = Math.max(dxMin, Math.min(dxMax, 0.018 * hullScale));
  const dxEl = $('dxSlider');
  dxEl.min = dxMin.toFixed(4);
  dxEl.max = dxMax.toFixed(4);
  dxEl.step = ((dxMax - dxMin) / 100).toFixed(4);
  dxEl.value = String(state.dxCutcell);
  $('dxVal').textContent = `${(state.dxCutcell * 1000).toFixed(0)} mm`;
}

function isSpeedSweepCase(c = state.activeCase) {
  return Boolean(c?.speedSweep && Array.isArray(c.speedSweep.points) && c.speedSweep.points.length >= 2);
}

function evalSpeedSweep(sweep, speedMps) {
  const pts = sweep?.points;
  if (!Array.isArray(pts) || pts.length === 0) return null;
  const u = Math.max(pts[0].speedMps, Math.min(pts[pts.length - 1].speedMps, speedMps));
  let lo = pts[0], hi = pts[pts.length - 1];
  for (let i = 0; i < pts.length - 1; i++) {
    if (u >= pts[i].speedMps && u <= pts[i + 1].speedMps) {
      lo = pts[i];
      hi = pts[i + 1];
      break;
    }
  }
  const span = Math.max(hi.speedMps - lo.speedMps, 1e-6);
  const t = Math.max(0, Math.min(1, (u - lo.speedMps) / span));
  const lerp = (k) => (lo[k] ?? 0) + t * ((hi[k] ?? 0) - (lo[k] ?? 0));
  return {
    speedMps: u,
    knots: u * 1.943844,
    fn: lerp('fn'),
    rwN: lerp('rwN'),
    rfN: lerp('rfN'),
    rtN: lerp('rtN'),
    peKw: lerp('peKw'),
    sinkMm: lerp('sinkMm'),
    trimDeg: lerp('trimDeg'),
    dryPct: lerp('dryPct'),
  };
}

function updateSpeedPanelUI() {
  const row = $('speedControls');
  if (!row) return;
  const sw = state.activeCase?.speedSweep ?? null;
  if (!sw || !Array.isArray(sw.points) || sw.points.length < 2) {
    row.hidden = true;
    return;
  }
  row.hidden = false;
  const uMin = sw.points[0].speedMps;
  const uMax = sw.points[sw.points.length - 1].speedMps;
  const sl = $('wakeSpeedSlider');
  if (sl) {
    sl.min = String(uMin);
    sl.max = String(uMax);
    sl.step = '0.1';
    sl.value = String(state.wakeSpeedMps);
  }
  const val = $('wakeSpeedVal');
  if (val) val.textContent = `${state.wakeSpeedMps.toFixed(1)} m/s`;
  const mBtn = $('steadyMotionBtn');
  if (mBtn) {
    mBtn.textContent = state.steadyMotion ? 'Pause' : 'Move';
    mBtn.classList.toggle('primary', state.steadyMotion);
  }
}

function computeRenderResolutionFor(el, isMoving) {
  const rect = el.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  let scale = dpr;
  let ssaa = 1;

  if (state.quality === '0.65') {
    scale = 0.65 * dpr;
  } else if (state.quality === '1') {
    scale = dpr;
  } else if (state.quality === '2') {
    scale = dpr;
    ssaa = state.dragging ? 1 : 2;
  } else {
    if (state.dragging) {
      scale = 0.65 * dpr;
    } else if (isMoving) {
      scale = Math.min(dpr, state.splitMode ? 1.0 : 1.25);
    } else if (state.settled) {
      scale = dpr;
      ssaa = state.splitMode ? 1 : 2;
    } else {
      scale = dpr;
    }
  }
  const width = Math.max(180, Math.round(rect.width * scale));
  const height = Math.max(130, Math.round(rect.height * scale));
  return { width, height, ssaa };
}

function computeRenderResolution() {
  return computeRenderResolutionFor($('stagePaneA') ?? $('canvasStage'), isActivelyAnimating());
}

function evalRudderPolar(polar, helmDeg) {
  if (!Array.isArray(polar) || polar.length === 0) return null;
  const sign = helmDeg < 0 ? -1 : 1;
  const a = Math.abs(helmDeg);
  let lo = polar[0];
  let hi = polar[polar.length - 1];
  for (let i = 0; i < polar.length - 1; i++) {
    if (a >= polar[i].helmDeg && a <= polar[i + 1].helmDeg) {
      lo = polar[i];
      hi = polar[i + 1];
      break;
    }
  }
  const span = Math.max(hi.helmDeg - lo.helmDeg, 1e-6);
  const t = Math.max(0, Math.min(1, (a - lo.helmDeg) / span));
  const lerp = (k) => (lo[k] ?? 0) + t * ((hi[k] ?? 0) - (lo[k] ?? 0));
  return {
    fyN: sign * lerp('fyN'),
    fxN: Math.max(0, lerp('fxN')),
    mzNm: sign * lerp('mzNm'),
    cl: sign * lerp('cl'),
    cd: Math.max(0, lerp('cd')),
  };
}

function updateRudderPanelUI() {
  const rud = state.activeCase?.propwash?.rudder ?? null;
  const panel = $('rudderPanel');
  if (!panel) return;
  if (!rud) {
    panel.hidden = true;
    return;
  }
  panel.hidden = false;
  const deg = state.helmDeg;
  const sl = $('helmSlider');
  if (sl) sl.value = String(deg);
  const val = $('helmVal');
  if (val) val.textContent = `${deg > 0 ? '+' : ''}${deg.toFixed(0)}°`;
  const note = $('rudderForceNote');
  if (note) {
    const f = evalRudderPolar(rud.polar, deg);
    if (f) {
      note.textContent =
        `3D k-ω SST CFD (V_slip 4.91 m/s): Fy ${f.fyN >= 0 ? '+' : ''}${f.fyN.toFixed(0)} N (CL ${f.cl >= 0 ? '+' : ''}${f.cl.toFixed(2)}) · ` +
        `Fx ${f.fxN.toFixed(0)} N (CD ${f.cd.toFixed(2)}) · Mz ${f.mzNm >= 0 ? '+' : ''}${f.mzNm.toFixed(2)} N·m`;
    } else {
      note.textContent = 'Drag to steer the NACA 0015 spade rudder live in the propwash.';
    }
  }
}

function buildPaneRenderOptions(c, trace, paneEl, simT, override = {}) {
  const isSweep = isSpeedSweepCase(c);
  const queryT = isSweep ? state.wakeSpeedMps : simT;
  const sample = trace
    ? sampleTraceAtTime(trace, queryT, { interpolate: isSweep ? true : state.interpolate })
    : null;
  const sliceNormal =
    state.sliceAxis === 'x' ? [1, 0, 0] :
    state.sliceAxis === 'z' ? [0, 0, 1] : [0, 1, 0];
  const isTransient = Boolean(trace && trace.frames.length > 1 && !isSweep);
  const isMoving = isSweep ? (state.steadyMotion && state.showEnv) : (state.playing && isTransient);
  const { width, height, ssaa } = computeRenderResolutionFor(paneEl, isMoving);
  const basePw = c?.propwash ?? null;
  const activePw = (state.showFlowFx && basePw)
    ? (basePw.rudder
        ? { ...basePw, rudder: { ...basePw.rudder, helmDeg: state.helmDeg } }
        : basePw)
    : null;
  const baseWake = c?.wakeFx ?? null;
  const activeWake = (state.showFlowFx && baseWake)
    ? (isSweep ? { ...baseWake, speedMps: state.wakeSpeedMps } : baseWake)
    : null;
  const envSpeed = isSweep ? state.wakeSpeedMps : (baseWake?.speedMps ?? 1.5);
  return {
    sample,
    opts: {
      width,
      height,
      mode: state.mode,
      azimuthDeg: state.azimuthDeg,
      elevationDeg: state.elevationDeg,
      distanceScale: state.distanceScale,
      panOffset: state.panOffset,
      cameraMode: state.cameraMode,
      cameraAnchor: c?.cameraAnchor ?? state.activeCase?.cameraAnchor ?? null,
      cg: sample ? sample.cg : [0, 0, 0],
      pivot: sample ? sample.pivot : [0, 0, 0],
      quat: sample ? sample.quat : [1, 0, 0, 0],
      demihullOffset: trace?.demihullOffset ?? 0.0,
      showWater: state.showWater,
      showLines: state.showLines,
      showFloor: state.showFloor,
      waveAmpScale: state.waveAmpScale,
      sliceNormal,
      sliceOffset: state.sliceOffset,
      dxCutcell: state.dxCutcell,
      ssaa,
      propwash: activePw,
      wakeFx: activeWake,
      courseYawRad: sample?.courseYawRad ?? 0.0,
      envMotion: (state.showEnv && baseWake)
        ? {
            enabled: true,
            speedMps: envSpeed,
            ...(c?.envMotion ?? {}),
            courseYawRad: sample?.courseYawRad ?? 0.0,
            shipXY: sample?.shipXY ?? null,
          }
        : null,
      simTime: isSweep ? (state.envTravelDist / Math.max(envSpeed, 0.1)) : simT,
      ...override,
    },
  };
}

function currentRenderOptions(override = {}) {
  return buildPaneRenderOptions(
    state.activeCase,
    state.trace,
    $('stagePaneA') ?? $('canvasStage'),
    state.simTime,
    override,
  );
}

function renderPane(rm, c, trace, paneEl, simT, override = {}) {
  const { sample, opts } = buildPaneRenderOptions(c, trace, paneEl, simT, override);

  if (sample && sample.waveA && state.showWater) {
    rm.setWavePair(
      sample.waveA,
      sample.waveB,
      sample.waveBlend,
      trace?.globalMaxAbsEta ?? 0,
    );
  } else {
    rm.clearWave();
  }

  if (state.showFlowFx && sample && sample.volA) {
    rm.setVolumePair(
      sample.volA,
      sample.volB,
      sample.volBlend,
      c?.volParams ?? null,
    );
  } else {
    rm.clearVolume();
  }

  if (state.showFlowFx && trace && c?.vortexRibbons) {
    const ribbonData = buildFoilRibbonTexData(
      trace,
      simT,
      c.vortexRibbons,
      { interpolate: state.interpolate },
    );
    rm.setVortexRibbons(ribbonData);
  } else {
    rm.clearVortexRibbons();
  }

  const info = rm.render(opts);
  return { sample, opts, info };
}

function formatShortDofHud(c, sample) {
  if (!sample) return '—';
  if (isSpeedSweepCase(c)) {
    const pt = evalSpeedSweep(c.speedSweep, state.wakeSpeedMps);
    if (pt) {
      return `RT ${(pt.rtN / 1000).toFixed(2)} kN (${pt.peKw.toFixed(1)} kW) · Squat ${pt.sinkMm >= 0 ? '+' : ''}${pt.sinkMm.toFixed(0)} mm · Trim ${pt.trimDeg >= 0 ? '+' : ''}${pt.trimDeg.toFixed(1)}°`;
    }
  }
  if (c?.readoutKind === 'prop') {
    return `T ${(sample.fx_n ?? 0).toFixed(0)} N · Helm ${state.helmDeg > 0 ? '+' : ''}${state.helmDeg.toFixed(0)}°`;
  }
  const [r, p] = sample.rpyDeg;
  const dz = (sample.cg[2] - (sample.pivot?.[2] ?? 0)) * 1000;
  return `Heave ${dz >= 0 ? '+' : ''}${dz.toFixed(0)} mm · Pitch ${p >= 0 ? '+' : ''}${p.toFixed(1)}° · Roll ${r >= 0 ? '+' : ''}${r.toFixed(1)}°`;
}

function renderOnce(override = {}) {
  if (!raymarcher || !state.brick) return null;
  const { sample, opts, info } = renderPane(
    raymarcher,
    state.activeCase,
    state.trace,
    $('stagePaneA') ?? $('canvasStage'),
    state.simTime,
    override,
  );

  const isSweep = isSpeedSweepCase();
  if (sample) {
    const [r, p, y] = sample.rpyDeg;
    const [cx, cy, cz] = sample.cg;
    const [px, py, pz] = sample.pivot ?? [0, 0, 0];
    const dx = cx - px, dy = cy - py, dz = cz - pz;
    const nFrames = state.trace.frames.length;
    if (isSweep) {
      const pt = evalSpeedSweep(state.activeCase.speedSweep, state.wakeSpeedMps);
      $('timeReadout').textContent = pt
        ? `Steady U = ${pt.speedMps.toFixed(1)} m/s (${pt.knots.toFixed(1)} kt · Fn = ${pt.fn.toFixed(2)})`
        : `Steady U = ${state.wakeSpeedMps.toFixed(1)} m/s`;
      $('sceneTag').textContent = pt
        ? `${pt.speedMps.toFixed(1)} m/s · Fn ${pt.fn.toFixed(2)}`
        : 'Steady 2-DOF';
      $('dofReadout').textContent = pt
        ? `Squat ${pt.sinkMm >= 0 ? '+' : ''}${pt.sinkMm.toFixed(1)} mm · Trim ${pt.trimDeg >= 0 ? '+' : ''}${pt.trimDeg.toFixed(2)}° · ` +
          `Rw ${(pt.rwN / 1000).toFixed(2)} kN · Rf ${(pt.rfN / 1000).toFixed(2)} kN · RT ${(pt.rtN / 1000).toFixed(2)} kN (${pt.peKw.toFixed(1)} kW)`
        : `Squat ${(dz * 1000).toFixed(1)} mm · Trim ${p >= 0 ? '+' : ''}${p.toFixed(2)}°`;
    } else if (nFrames > 1) {
      $('timeReadout').textContent = state.activeCase?.readoutKind === 'prop'
        ? `Visual rev ${(sample.t_s / 1.2).toFixed(2)} · frame ${sample.frameIdx + 1}/${nFrames}`
        : `t = ${sample.t_s.toFixed(2)} s · frame ${sample.frameIdx + 1}/${nFrames}`;
      $('timeSlider').value = String(sample.t_s);
      if (state.activeCase?.readoutKind === 'prop') {
        const shaftDeg = ((r % 360) + 360) % 360;
        const rud = state.activeCase?.propwash?.rudder;
        const rf = rud ? evalRudderPolar(rud.polar, state.helmDeg) : null;
        const rudStr = rud
          ? (rf
              ? ` · Helm ${state.helmDeg > 0 ? '+' : ''}${state.helmDeg.toFixed(0)}° (Fy ${rf.fyN >= 0 ? '+' : ''}${rf.fyN.toFixed(0)} N, Fx ${rf.fxN.toFixed(0)} N)`
              : ` · Helm ${state.helmDeg > 0 ? '+' : ''}${state.helmDeg.toFixed(0)}°`)
          : '';
        $('dofReadout').textContent =
          `Shaft ${shaftDeg.toFixed(0)}° · Thrust ${(sample.fx_n ?? 0).toFixed(1)} N · Torque ${(sample.fz_n ?? 0).toFixed(2)} N·m${rudStr}`;
      } else {
        const fStr = sample.fx_n != null
          ? ` · Fx ${sample.fx_n.toFixed(1)} N · Fz ${(sample.fz_n ?? 0).toFixed(1)} N`
          : '';
        const hasHoriz = state.trace.frames.some(f => Math.abs(f.cg[0] - (f.pivot?.[0] ?? 0)) > 1e-3 || Math.abs(f.cg[1] - (f.pivot?.[1] ?? 0)) > 1e-3);
        const hasYaw = state.trace.frames.some(f => Math.abs(f.rpyDeg[2]) > 0.05);
        const posStr = hasHoriz
          ? `Surge ${(dx * 1000 >= 0 ? '+' : '')}${(dx * 1000).toFixed(0)} · Sway ${(dy * 1000 >= 0 ? '+' : '')}${(dy * 1000).toFixed(0)} · Heave ${(dz * 1000 >= 0 ? '+' : '')}${(dz * 1000).toFixed(1)} mm`
          : `Heave ${(dz * 1000 >= 0 ? '+' : '')}${(dz * 1000).toFixed(1)} mm`;
        const yawStr = hasYaw ? ` · Yaw ${(y >= 0 ? '+' : '')}${y.toFixed(1)}°` : '';
        $('dofReadout').textContent =
          `${posStr} · Pitch ${(p >= 0 ? '+' : '')}${p.toFixed(2)}° · Roll ${(r >= 0 ? '+' : '')}${r.toFixed(2)}°${yawStr}${fStr}`;
      }
    } else {
      $('timeReadout').textContent = 'Steady 2-DOF equilibrium';
      $('dofReadout').textContent = `Heave ${(dz * 1000).toFixed(1)} mm · Pitch ${(p >= 0 ? '+' : '')}${p.toFixed(2)}°`;
    }
  }

  $('hudText').textContent = state.splitMode
    ? formatShortDofHud(state.activeCase, sample)
    : (`${opts.width}×${opts.height}${opts.ssaa >= 2 ? ' · 2×SSAA' : ''} · ${state.mode} · ` +
       `az ${state.azimuthDeg.toFixed(0)}° el ${state.elevationDeg.toFixed(0)}°`);

  // Render synced right pane B when in Side-by-side A/B split mode
  if (state.splitMode && raymarcherB && state.partnerCase && state.partnerBrick && state.partnerTrace) {
    const t0A = state.trace?.frames?.[0]?.t_s ?? 0;
    const durA = Math.max(traceDuration(state.trace), 1e-4);
    const t0B = state.partnerTrace.frames?.[0]?.t_s ?? 0;
    const durB = traceDuration(state.partnerTrace);
    // Use exact matched physical timestamp when durations match, else match normalized phase (e.g. VLM rev vs CFD time)
    const simTB = (Math.abs(durA - durB) < 0.25 * Math.max(durA, durB, 0.1))
      ? Math.max(t0B, Math.min(t0B + durB, state.simTime))
      : (t0B + Math.max(0, Math.min(1, (state.simTime - t0A) / durA)) * durB);
    const resB = renderPane(
      raymarcherB,
      state.partnerCase,
      state.partnerTrace,
      $('stagePaneB'),
      simTB,
      override,
    );
    $('hudTextB').textContent = formatShortDofHud(state.partnerCase, resB.sample);
  }

  drawTelemetryPlot(sample);
  return info;
}

function drawTelemetryPlot(activeSample = null) {
  const box = $('plotWrap');
  const canvas = $('plotCanvas');
  if (!canvas || !box || !state.trace) return;
  const frames = state.trace.frames;
  if (frames.length < 2) {
    box.hidden = true;
    return;
  }
  box.hidden = false;

  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(180, Math.round(rect.width * dpr));
  const h = Math.max(58, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  const dark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = dark ? '#0a0e14' : '#ffffff';
  ctx.fillRect(0, 0, w, h);

  const isSweep = isSpeedSweepCase();
  const plotSelect = $('plotSeriesSelect');
  if (plotSelect) plotSelect.hidden = isSweep;

  let series;
  if (isSweep) {
    const pts = state.activeCase.speedSweep.points;
    series = [
      { label: 'Total RT (kN)', color: dark ? '#38bdf8' : '#0284c7', vals: pts.map(p => p.rtN / 1000) },
      { label: 'Wave Rw (kN)', color: dark ? '#fb923c' : '#c2410c', vals: pts.map(p => p.rwN / 1000) },
    ];
  } else if (state.plotSeries === 'translation') {
    const p0 = frames[0].pivot;
    const hasHoriz = frames.some(f => Math.abs(f.cg[0] - p0[0]) > 1e-3 || Math.abs(f.cg[1] - p0[1]) > 1e-3);
    series = [
      { label: 'Heave (mm)', color: dark ? '#fb923c' : '#c2410c', vals: frames.map(f => (f.cg[2] - p0[2]) * 1000) },
    ];
    if (hasHoriz) {
      series.push(
        { label: 'Surge (mm)', color: dark ? '#38bdf8' : '#0284c7', vals: frames.map(f => (f.cg[0] - p0[0]) * 1000) },
        { label: 'Sway (mm)', color: dark ? '#34d399' : '#059669', vals: frames.map(f => (f.cg[1] - p0[1]) * 1000) },
      );
    }
  } else if (state.plotSeries === 'forces') {
    series = [
      { label: 'Fx (N)', color: dark ? '#38bdf8' : '#0284c7', vals: frames.map(f => f.fx_n ?? 0) },
      { label: 'Fz (N)', color: dark ? '#fb923c' : '#c2410c', vals: frames.map(f => f.fz_n ?? 0) },
    ];
  } else {
    const hasYaw = frames.some(f => Math.abs(f.rpyDeg[2]) > 0.05);
    series = [
      { label: 'Pitch (°)', color: dark ? '#fb923c' : '#c2410c', vals: frames.map(f => f.rpyDeg[1]) },
      { label: 'Roll (°)', color: dark ? '#38bdf8' : '#0284c7', vals: frames.map(f => f.rpyDeg[0]) },
    ];
    if (hasYaw) {
      series.push({ label: 'Yaw (°)', color: dark ? '#34d399' : '#059669', vals: frames.map(f => f.rpyDeg[2]) });
    }
  }

  let vMin = Infinity, vMax = -Infinity;
  for (const s of series) {
    for (const v of s.vals) {
      if (v < vMin) vMin = v;
      if (v > vMax) vMax = v;
    }
  }
  if (!Number.isFinite(vMin) || Math.abs(vMax - vMin) < 1e-6) {
    vMin = -1; vMax = 1;
  }
  const pad = 0.12 * (vMax - vMin);
  vMin -= pad; vMax += pad;

  const t0 = frames[0].t_s;
  const tSpan = Math.max(frames[frames.length - 1].t_s - t0, 1e-6);
  const ml = 8 * dpr, mr = 8 * dpr, mt = 16 * dpr, mb = 6 * dpr;
  const pw = w - ml - mr;
  const ph = h - mt - mb;

  if (vMin < 0 && vMax > 0) {
    const zy = mt + ph * (1 - (0 - vMin) / (vMax - vMin));
    ctx.strokeStyle = dark ? '#263041' : '#e2e8f0';
    ctx.lineWidth = 1 * dpr;
    ctx.beginPath();
    ctx.moveTo(ml, zy);
    ctx.lineTo(ml + pw, zy);
    ctx.stroke();
  }

  for (const s of series) {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 1.6 * dpr;
    ctx.beginPath();
    for (let i = 0; i < frames.length; i++) {
      const x = ml + ((frames[i].t_s - t0) / tSpan) * pw;
      const y = mt + ph * (1 - (s.vals[i] - vMin) / (vMax - vMin));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  ctx.font = `${10.5 * dpr}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  let lx = ml + 2 * dpr;
  for (const s of series) {
    ctx.fillStyle = s.color;
    ctx.fillText(s.label, lx, 11 * dpr);
    lx += (s.label.length * 6.8 + 14) * dpr;
  }

  const curT = isSweep ? state.wakeSpeedMps : (activeSample ? activeSample.t_s : state.simTime);
  const px = ml + Math.max(0, Math.min(1, (curT - t0) / tSpan)) * pw;
  ctx.strokeStyle = dark ? '#e6edf3' : '#0f172a';
  ctx.lineWidth = 1.3 * dpr;
  ctx.beginPath();
  ctx.moveTo(px, mt);
  ctx.lineTo(px, mt + ph);
  ctx.stroke();
}

async function fetchCachedBrick(url, name) {
  if (!brickCache.has(url)) {
    brickCache.set(url, loadBrickFromUrl(url, name));
  }
  try {
    return await brickCache.get(url);
  } catch (err) {
    brickCache.delete(url);
    throw err;
  }
}

async function fetchCachedTrace(url) {
  const v = state.manifest?.version;
  const fetchUrl = (v && !url.includes('?')) ? `${url}?v=${v}` : url;
  if (!traceCache.has(fetchUrl)) {
    traceCache.set(fetchUrl, loadTraceFromUrl(fetchUrl));
  }
  try {
    return await traceCache.get(fetchUrl);
  } catch (err) {
    traceCache.delete(fetchUrl);
    throw err;
  }
}

function fmtSolveTime(sec) {
  if (!Number.isFinite(sec) || sec <= 0) return '—';
  if (sec < 1.0) return `${Math.round(sec * 1000)} ms`;
  if (sec < 10.0) return `${sec.toFixed(2)} s`;
  return `${sec.toFixed(1)} s`;
}

function renderCaseDetails(c, brickMeta) {
  if ($('caseTitle')) $('caseTitle').textContent = c.title;
  if ($('caseBadge')) $('caseBadge').textContent = c.categoryLabel;
  if ($('caseSolver')) $('caseSolver').textContent = c.solver;
  if ($('caseSummary')) $('caseSummary').textContent = c.summary;
  if ($('reproCmd')) $('reproCmd').textContent = c.reproCommand;

  // Prominent runtime banner above viewport (breaks out @grad optimization time when present)
  const hasOpt = Number.isFinite(c.optWallS) && c.optWallS > 0;
  const optGroup = $('runtimeOptGroup');
  const sep = $('runtimeSep');
  if (hasOpt) {
    $('runtimeOptLabel').textContent = c.optLabel ?? '@grad opt';
    $('runtimeOptValue').textContent = fmtSolveTime(c.optWallS);
    $('runtimeSimLabel').textContent = c.simLabel ?? 'Final sim';
    optGroup.hidden = false;
    sep.hidden = false;
  } else {
    $('runtimeSimLabel').textContent = 'Simulation runtime';
    optGroup.hidden = true;
    sep.hidden = true;
  }
  $('runtimeValue').textContent = fmtSolveTime(c.solveWallS);
  const metaParts = [];
  if (c.runtimeNote) {
    metaParts.push(c.runtimeNote);
  } else if (c.simDurationS && c.simDurationS > 0) {
    const rtRatio = c.solveWallS > 0 ? (c.simDurationS / c.solveWallS) : 0;
    metaParts.push(`${c.simDurationS.toFixed(2)} s simulated`);
    if (rtRatio > 0) metaParts.push(`${rtRatio >= 1 ? rtRatio.toFixed(1) + '× realtime' : (1 / rtRatio).toFixed(1) + '× slower than realtime'}`);
  } else {
    metaParts.push('steady equilibrium');
  }
  if (c.tankWidthM && c.tankWidthM > 0) metaParts.push(`${c.tankWidthM.toFixed(1)} m wide tank`);
  metaParts.push(state.manifest?.backend ?? 'Apple Metal');
  $('runtimeMeta').textContent = metaParts.join(' · ');

  const cmpBtn = $('compareBtn');
  const splitBtn = $('splitBtn');
  if (c.compareWith && c.compareLabel) {
    cmpBtn.textContent = c.compareLabel;
    cmpBtn.dataset.targetCase = c.compareWith;
    cmpBtn.hidden = false;
    if (splitBtn) splitBtn.hidden = false;
  } else {
    cmpBtn.hidden = true;
    delete cmpBtn.dataset.targetCase;
    if (splitBtn) splitBtn.hidden = true;
  }

  const dl = $('caseMetrics');
  if (dl) {
    dl.innerHTML = '';
    for (const m of c.metrics) {
      const tr = document.createElement('tr');
      const th = document.createElement('th');
      th.textContent = m.label;
      const td = document.createElement('td');
      td.textContent = m.value;
      tr.append(th, td);
      dl.append(tr);
    }
    if (brickMeta) {
      const tr = document.createElement('tr');
      const th = document.createElement('th');
      th.textContent = 'SDF brick / trace';
      const td = document.createElement('td');
      td.textContent =
        `${brickMeta.dims.join('×')} (h = ${brickMeta.spacing_mm} mm, ${fmtKB(brickMeta.bytes_gz)} gz) · ` +
        `trace ${fmtKB(c.bytesGz)} gz`;
      tr.append(th, td);
      dl.append(tr);
    }
  }
}

function syncCaseButtons() {
  const activeId = state.activeCase?.id;
  for (const btn of document.querySelectorAll('[data-case-id]')) {
    const isSel = btn.dataset.caseId === activeId;
    btn.setAttribute('aria-pressed', isSel ? 'true' : 'false');
    btn.classList.toggle('is-active', isSel);
  }
}

function applySplitLayoutUI() {
  const stage = $('canvasStage');
  const paneB = $('stagePaneB');
  const lblA = $('paneLabelA');
  const lblB = $('paneLabelB');
  const splitBtn = $('splitBtn');
  const active = Boolean(state.splitMode && state.partnerCase && state.partnerBrick && state.partnerTrace);
  stage?.classList.toggle('split-mode', active);
  if (paneB) paneB.hidden = !active;
  if (lblA) {
    lblA.hidden = !active;
    if (active && state.activeCase) {
      lblA.textContent = `${state.activeCase.shortTitle} · ${fmtSolveTime(state.activeCase.solveWallS)}`;
    }
  }
  if (lblB && active && state.partnerCase) {
    lblB.textContent = `${state.partnerCase.shortTitle} · ${fmtSolveTime(state.partnerCase.solveWallS)}`;
  }
  if ($('sceneTagB') && active && state.partnerTrace) {
    $('sceneTagB').textContent = state.partnerTrace.frames.length > 1
      ? `${state.partnerTrace.frames.length} frames`
      : 'Steady';
  }
  if (splitBtn) {
    splitBtn.setAttribute('aria-pressed', active ? 'true' : 'false');
    splitBtn.textContent = active ? 'Single view' : 'Side-by-side';
  }
}

async function setSplitMode(enabled, { updateUrl = true } = {}) {
  const c = state.activeCase;
  if (!enabled || !c?.compareWith) {
    state.splitMode = false;
    state.partnerCase = null;
    state.partnerBrick = null;
    state.partnerTrace = null;
    applySplitLayoutUI();
    if (updateUrl) {
      const u = new URL(window.location.href);
      u.searchParams.delete('split');
      window.history.replaceState(null, '', u.toString());
    }
    requestRender(false);
    return;
  }

  const partner = state.manifest?.cases.find((x) => x.id === c.compareWith);
  if (!partner) return;

  const reqId = state.loadReqId;
  const cachedBoth = brickCache.has(partner.brickUrl) && traceCache.has(partner.traceUrl);
  if (!cachedBoth) {
    const pBrickInfo = state.manifest.bricks[partner.brickId];
    setLoading(true, `Fetching ${partner.shortTitle} for side-by-side (${fmtKB((pBrickInfo?.bytes_gz ?? 0) + partner.bytesGz)} gz)…`);
  }

  try {
    const [pBrick, pTrace] = await Promise.all([
      fetchCachedBrick(partner.brickUrl, partner.brickId),
      fetchCachedTrace(partner.traceUrl),
    ]);
    if (reqId !== state.loadReqId) return;

    if (!raymarcherB) {
      raymarcherB = new WebGLSdfRaymarcher($('glCanvasB'));
    }
    raymarcherB.setBrick(pBrick, null);
    state.partnerCase = partner;
    state.partnerBrick = pBrick;
    state.partnerTrace = pTrace;
    state.splitMode = true;
    applySplitLayoutUI();
    if (updateUrl) {
      const u = new URL(window.location.href);
      u.searchParams.set('split', '1');
      window.history.replaceState(null, '', u.toString());
    }
    setLoading(false);
    state.settled = false;
    requestRender(false);
  } catch (err) {
    if (reqId === state.loadReqId) {
      setLoading(false);
      state.splitMode = false;
      applySplitLayoutUI();
      showError(`Could not open side-by-side view for "${partner.shortTitle}": ${err.message ?? err}`);
    }
  }
}

async function selectCase(caseId, { updateUrl = true, scrollIntoView = false, preserveViewAndTime = false } = {}) {
  if (!state.manifest) return;
  const c = state.manifest.cases.find((x) => x.id === caseId) ?? state.manifest.cases[0];
  if (!c) return;

  const isPairedFlip = Boolean(
    state.activeCase &&
    state.activeCase.id !== c.id &&
    (state.activeCase.compareWith === c.id || c.compareWith === state.activeCase.id),
  );
  const keepView = preserveViewAndTime || isPairedFlip;

  const savedCam = keepView
    ? {
        azimuthDeg: state.azimuthDeg,
        elevationDeg: state.elevationDeg,
        distanceScale: state.distanceScale,
        cameraMode: state.cameraMode,
        panOffset: [...state.panOffset],
        waveAmpScale: state.waveAmpScale,
        simTime: state.simTime,
        playing: state.playing,
      }
    : null;

  const reqId = ++state.loadReqId;
  state.activeCase = c;
  syncCaseButtons();
  showError('');

  const brickInfo = state.manifest.bricks[c.brickId];
  renderCaseDetails(c, brickInfo);

  if (updateUrl) {
    const u = new URL(window.location.href);
    u.searchParams.set('case', c.id);
    window.history.replaceState(null, '', u.toString());
  }
  if (scrollIntoView) {
    $('viewerSection')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  const cachedBoth = brickCache.has(c.brickUrl) && traceCache.has(c.traceUrl);
  if (!cachedBoth) {
    setLoading(true, `Fetching ${c.shortTitle} (${fmtKB((brickInfo?.bytes_gz ?? 0) + c.bytesGz)} gzipped)…`);
  }

  try {
    const [brick, trace] = await Promise.all([
      fetchCachedBrick(c.brickUrl, c.brickId),
      fetchCachedTrace(c.traceUrl),
    ]);
    if (reqId !== state.loadReqId) return;

    state.brick = brick;
    state.trace = trace;
    state.demihullOffset = trace.demihullOffset ?? 0.0;

    // Reset camera & wave scale to case defaults (unless doing paired A/B flip)
    if (savedCam) {
      state.azimuthDeg = savedCam.azimuthDeg;
      state.elevationDeg = savedCam.elevationDeg;
      state.distanceScale = savedCam.distanceScale;
      state.cameraMode = savedCam.cameraMode;
      state.panOffset = savedCam.panOffset;
    } else {
      const cam = c.defaultCamera ?? {};
      state.azimuthDeg = cam.azimuthDeg ?? -132;
      state.elevationDeg = cam.elevationDeg ?? 24;
      state.distanceScale = cam.distanceScale ?? 1.65;
      state.cameraMode = cam.cameraMode ?? 'rest';
      state.panOffset = Array.isArray(cam.panOffset) ? [...cam.panOffset] : [0, 0, 0];
    }
    state.waveAmpScale = savedCam ? savedCam.waveAmpScale : (c.defaultWaveScale ?? 1.0);
    $('waveAmpSlider').value = String(state.waveAmpScale);
    $('waveAmpVal').textContent = `${state.waveAmpScale.toFixed(2)}×`;

    state.helmDeg = c.propwash?.rudder?.helmDeg ?? 18.0;
    updateRudderPanelUI();

    state.wakeSpeedMps = c.speedSweep?.defaultSpeedMps ?? 7.0;
    const urlParamsInit = new URLSearchParams(window.location.search);
    state.steadyMotion = urlParamsInit.get('paused') !== '1';
    state.envTravelDist = 0.0;
    updateSpeedPanelUI();

    if (!savedCam) {
      state.showWater = c.defaultShowWater !== false;
      $('waterChk').checked = state.showWater;
    }

    state.plotSeries = c.defaultPlotSeries ?? 'forces';
    $('plotSeriesSelect').value = state.plotSeries;

    raymarcher.setBrick(brick, null);
    updateSliceControlsFromBrick();

    const isSweep = isSpeedSweepCase(c);
    const isTransient = trace.frames.length > 1 && !isSweep;
    const urlParams = new URLSearchParams(window.location.search);
    const startPaused = urlParams.get('paused') === '1';
    state.playing = savedCam ? (isTransient && savedCam.playing) : (isTransient && !startPaused);
    const reqQuality = urlParams.get('quality');
    if (reqQuality && ['auto', '0.65', '1', '2'].includes(reqQuality)) {
      state.quality = reqQuality;
      $('resSelect').value = reqQuality;
    }
    const reqMode = urlParams.get('mode');
    if (reqMode && ['shaded', 'cutaway', 'cutcell', 'zebra', 'diag'].includes(reqMode)) {
      state.mode = reqMode;
      $('modeSelect').value = reqMode;
      const isSlice = reqMode === 'cutaway' || reqMode === 'cutcell';
      $('slicePanel').hidden = !isSlice;
      $('dxRow').hidden = reqMode !== 'cutcell';
    }
    const reqCam = urlParams.get('cam');
    if (reqCam && !savedCam) {
      const parts = reqCam.split(',').map(Number);
      if (parts.length === 3 && parts.every(Number.isFinite)) {
        [state.azimuthDeg, state.elevationDeg, state.distanceScale] = parts;
      }
    }
    const t0 = trace.frames[0]?.t_s ?? 0.0;
    const dur = traceDuration(trace);
    if (savedCam && isTransient) {
      state.simTime = Math.max(t0, Math.min(t0 + dur, savedCam.simTime));
    } else {
      state.simTime = isTransient && startPaused
        ? trace.frames[Math.floor(trace.frames.length * 0.65)].t_s
        : t0;
    }
    const slider = $('timeSlider');
    slider.min = String(t0);
    slider.max = String(t0 + Math.max(dur, 1e-4));
    slider.value = String(state.simTime);

    $('playbackControls').hidden = !isTransient;
    $('playBtn').textContent = state.playing ? 'Pause' : 'Play';
    $('sceneTag').textContent = isTransient
      ? `${trace.frames.length} CFD frames`
      : (isSweep ? `${state.wakeSpeedMps.toFixed(1)} m/s` : 'Steady 2-DOF');

    const wantSplit = Boolean(c.compareWith) && (state.splitMode || urlParams.get('split') === '1');
    if (wantSplit) {
      await setSplitMode(true, { updateUrl: false });
      if (reqId !== state.loadReqId) return;
    } else {
      state.splitMode = false;
      state.partnerCase = null;
      state.partnerBrick = null;
      state.partnerTrace = null;
      applySplitLayoutUI();
      setLoading(false);
    }
    state.settled = false;
    requestRender(false);
  } catch (err) {
    if (reqId === state.loadReqId) {
      setLoading(false);
      showError(`Could not load case "${c.title}": ${err.message ?? err}`);
    }
  }
}

function buildCasePickerAndTable(manifest) {
  const picker = $('casePicker');
  const tbody = $('casesTbody');
  if (!picker && !tbody) return;
  if (picker) picker.innerHTML = '';
  if (tbody) tbody.innerHTML = '';

  for (const c of manifest.cases) {
    if (picker) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'case-pill';
      btn.dataset.caseId = c.id;
      btn.dataset.category = c.category;
      btn.setAttribute('aria-pressed', 'false');
      btn.innerHTML =
        `<span class="case-pill-title"></span>` +
        `<span class="case-pill-meta"></span>`;
      btn.querySelector('.case-pill-title').textContent = c.shortTitle;
      btn.querySelector('.case-pill-meta').textContent =
        `${c.categoryLabel} · ${c.kind === 'transient' ? 'animated' : 'steady'}`;
      btn.addEventListener('click', () => selectCase(c.id));
      picker.append(btn);
    }

    if (tbody) {
      const b = manifest.bricks[c.brickId];
      const tr = document.createElement('tr');
      tr.dataset.category = c.category;
      const cols = [
        c.title,
        c.solver,
        c.tableRow.geometry,
        c.tableRow.regime,
        c.tableRow.keyResult,
        c.tableRow.grid,
        (Number.isFinite(c.optWallS) && c.optWallS > 0)
          ? `${fmtSolveTime(c.optWallS)} opt · ${fmtSolveTime(c.solveWallS)} sim`
          : fmtSolveTime(c.solveWallS),
        fmtKB((b?.bytes_gz ?? 0) + c.bytesGz),
      ];
      const labels = ['Case', 'Solver', 'Geometry', 'Regime', 'Key result', 'Grid / Tank', 'Solve time', 'Size (gz)'];
      cols.forEach((val, idx) => {
        const td = document.createElement('td');
        td.dataset.l = labels[idx];
        if (idx === 0) {
          const a = document.createElement('a');
          a.href = `result-${encodeURIComponent(c.id)}.html`;
          a.textContent = val;
          a.style.fontWeight = '600';
          td.append(a);
        } else if (idx === 1) {
          const code = document.createElement('code');
          code.textContent = val;
          td.append(code);
        } else {
          td.textContent = val;
          if (idx === 6 || idx === 7) td.className = 'num';
        }
        tr.append(td);
      });
      tbody.append(tr);
    }
  }
}

function applyCategoryFilter(cat) {
  state.activeFilter = cat;
  for (const btn of document.querySelectorAll('[data-filter]')) {
    btn.setAttribute('aria-pressed', btn.dataset.filter === cat ? 'true' : 'false');
  }
  for (const pill of document.querySelectorAll('#casePicker .case-pill')) {
    pill.hidden = cat !== 'all' && pill.dataset.category !== cat;
  }
}

function bindUI() {
  const stage = $('canvasStage');

  stage.addEventListener('pointerdown', (e) => {
    if (e.target.closest('button, select, input')) return;
    stage.setPointerCapture(e.pointerId);
    state.dragging = true;
    state.dragMode = (e.button === 2 || e.shiftKey) ? 'pan' : 'orbit';
    state.lastPtr = [e.clientX, e.clientY];
    requestRender(false);
  });

  stage.addEventListener('pointermove', (e) => {
    if (!state.dragging) return;
    const dx = e.clientX - state.lastPtr[0];
    const dy = e.clientY - state.lastPtr[1];
    state.lastPtr = [e.clientX, e.clientY];
    if (state.dragMode === 'orbit') {
      state.azimuthDeg -= dx * 0.45;
      state.elevationDeg = Math.max(-84, Math.min(84, state.elevationDeg + dy * 0.35));
    } else {
      const anchorScale = state.activeCase?.cameraAnchor?.scale;
      const m = state.brick?.meta;
      const scale = (Number.isFinite(anchorScale) && anchorScale > 0)
        ? anchorScale
        : (m ? Math.max((m.dims[0] - 1) * m.spacing[0], 1.0) : 2.0);
      const panRate = 0.002 * scale * state.distanceScale;
      const az = (state.azimuthDeg * Math.PI) / 180.0;
      const rx = -Math.sin(az), ry = Math.cos(az);
      state.panOffset[0] -= dx * panRate * rx;
      state.panOffset[1] -= dx * panRate * ry;
      state.panOffset[2] += dy * panRate;
    }
    requestRender(false);
  });

  const endDrag = () => {
    if (!state.dragging) return;
    state.dragging = false;
    requestRender(false);
  };
  stage.addEventListener('pointerup', endDrag);
  stage.addEventListener('pointercancel', endDrag);
  stage.addEventListener('contextmenu', (e) => e.preventDefault());

  stage.addEventListener('wheel', (e) => {
    e.preventDefault();
    const factor = Math.exp(e.deltaY * 0.0012);
    state.distanceScale = Math.max(0.45, Math.min(6.0, state.distanceScale * factor));
    requestRender(false);
  }, { passive: false });

  stage.addEventListener('dblclick', () => {
    const cam = state.activeCase?.defaultCamera ?? {};
    state.azimuthDeg = cam.azimuthDeg ?? -132;
    state.elevationDeg = cam.elevationDeg ?? 24;
    state.distanceScale = cam.distanceScale ?? 1.65;
    state.panOffset = Array.isArray(cam.panOffset) ? [...cam.panOffset] : [0, 0, 0];
    requestRender(false);
  });

  // Paired A/B comparison toggle & side-by-side split mode
  $('compareBtn').addEventListener('click', () => {
    const target = $('compareBtn').dataset.targetCase;
    if (!target) return;
    if (window.__LOCKED_CASE_ID__) {
      window.location.href = `result-${encodeURIComponent(target)}.html`;
    } else {
      selectCase(target, { preserveViewAndTime: true });
    }
  });

  $('splitBtn')?.addEventListener('click', () => {
    setSplitMode(!state.splitMode);
  });

  // Category filter buttons
  for (const btn of document.querySelectorAll('[data-filter]')) {
    btn.addEventListener('click', () => applyCategoryFilter(btn.dataset.filter));
  }

  // Camera presets
  for (const btn of document.querySelectorAll('[data-cam]')) {
    btn.addEventListener('click', () => {
      const cam = state.activeCase?.defaultCamera ?? {};
      if (btn.dataset.cam === 'reset') {
        state.azimuthDeg = cam.azimuthDeg ?? -132;
        state.elevationDeg = cam.elevationDeg ?? 24;
        state.distanceScale = cam.distanceScale ?? 1.65;
        state.panOffset = Array.isArray(cam.panOffset) ? [...cam.panOffset] : [0, 0, 0];
      } else {
        const [az, el, dist] = btn.dataset.cam.split(',').map(Number);
        state.azimuthDeg = az;
        state.elevationDeg = el;
        state.distanceScale = dist;
        state.panOffset = [0, 0, 0];
      }
      requestRender(false);
    });
  }

  // Mode & display controls
  $('modeSelect').addEventListener('change', (e) => {
    state.mode = e.target.value;
    const isSlice = state.mode === 'cutaway' || state.mode === 'cutcell';
    $('slicePanel').hidden = !isSlice;
    $('dxRow').hidden = state.mode !== 'cutcell';
    requestRender(false);
  });

  $('resSelect').addEventListener('change', (e) => {
    state.quality = e.target.value;
    requestRender(false);
  });

  $('waterChk').addEventListener('change', (e) => {
    state.showWater = e.target.checked;
    requestRender(false);
  });

  $('fxChk').addEventListener('change', (e) => {
    state.showFlowFx = e.target.checked;
    requestRender(false);
  });

  $('envChk').addEventListener('change', (e) => {
    state.showEnv = e.target.checked;
    requestRender(false);
  });

  $('linesChk').addEventListener('change', (e) => {
    state.showLines = e.target.checked;
    requestRender(false);
  });

  $('floorChk').addEventListener('change', (e) => {
    state.showFloor = e.target.checked;
    requestRender(false);
  });

  $('waveAmpSlider').addEventListener('input', (e) => {
    state.waveAmpScale = Number(e.target.value);
    $('waveAmpVal').textContent = `${state.waveAmpScale.toFixed(2)}×`;
    requestRender(false);
  });

  $('steadyMotionBtn')?.addEventListener('click', () => {
    state.steadyMotion = !state.steadyMotion;
    updateSpeedPanelUI();
    requestRender(false);
  });

  $('wakeSpeedSlider')?.addEventListener('input', (e) => {
    state.wakeSpeedMps = Number(e.target.value);
    updateSpeedPanelUI();
    requestRender(false);
  });

  for (const btn of document.querySelectorAll('[data-wake-speed]')) {
    btn.addEventListener('click', () => {
      const sw = state.activeCase?.speedSweep;
      const pts = sw?.points ?? [];
      const u = Number(btn.dataset.wakeSpeed);
      if (pts.length >= 2) {
        state.wakeSpeedMps = Math.max(pts[0].speedMps, Math.min(pts[pts.length - 1].speedMps, u));
      } else {
        state.wakeSpeedMps = u;
      }
      updateSpeedPanelUI();
      requestRender(false);
    });
  }

  $('helmSlider')?.addEventListener('input', (e) => {
    state.helmDeg = Number(e.target.value);
    updateRudderPanelUI();
    requestRender(false);
  });

  for (const btn of document.querySelectorAll('[data-helm]')) {
    btn.addEventListener('click', () => {
      state.helmDeg = Number(btn.dataset.helm);
      updateRudderPanelUI();
      requestRender(false);
    });
  }

  $('sliceAxisSelect').addEventListener('change', (e) => {
    state.sliceAxis = e.target.value;
    updateSliceControlsFromBrick();
    requestRender(false);
  });

  $('sliceOffSlider').addEventListener('input', (e) => {
    state.sliceOffset = Number(e.target.value);
    $('sliceOffVal').textContent = `${state.sliceOffset.toFixed(2)} m`;
    requestRender(false);
  });

  $('dxSlider').addEventListener('input', (e) => {
    state.dxCutcell = Number(e.target.value);
    $('dxVal').textContent = `${(state.dxCutcell * 1000).toFixed(0)} mm`;
    requestRender(false);
  });

  // Playback controls
  $('playBtn').addEventListener('click', () => {
    state.playing = !state.playing;
    $('playBtn').textContent = state.playing ? 'Pause' : 'Play';
    requestRender(false);
  });

  const stepFrame = (delta) => {
    if (!state.trace || state.trace.frames.length < 2) return;
    state.playing = false;
    $('playBtn').textContent = 'Play';
    const cur = sampleTraceAtTime(state.trace, state.simTime, { interpolate: false });
    const n = state.trace.frames.length;
    const nextIdx = (cur.frameIdx + delta + n) % n;
    state.simTime = state.trace.frames[nextIdx].t_s;
    requestRender(false);
  };
  $('stepBackBtn').addEventListener('click', () => stepFrame(-1));
  $('stepFwdBtn').addEventListener('click', () => stepFrame(+1));

  $('speedSelect').addEventListener('change', (e) => {
    state.speed = Number(e.target.value);
  });

  $('interpChk').addEventListener('change', (e) => {
    state.interpolate = e.target.checked;
    requestRender(false);
  });

  $('timeSlider').addEventListener('input', (e) => {
    state.playing = false;
    $('playBtn').textContent = 'Play';
    state.simTime = Number(e.target.value);
    requestRender(false);
  });

  $('plotSeriesSelect').addEventListener('change', (e) => {
    state.plotSeries = e.target.value;
    drawTelemetryPlot();
  });

  // Click/drag on telemetry plot scrubs time (or speed on steady wake sweeps)
  const plotCanvas = $('plotCanvas');
  let scrubbingPlot = false;
  const scrubPlotAt = (clientX) => {
    if (!state.trace || state.trace.frames.length < 2) return;
    const rect = plotCanvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(rect.width, 1)));
    const t0 = state.trace.frames[0].t_s;
    const dur = traceDuration(state.trace);
    if (isSpeedSweepCase()) {
      state.wakeSpeedMps = Math.round((t0 + frac * dur) * 10) / 10;
      updateSpeedPanelUI();
      requestRender(false);
      return;
    }
    state.playing = false;
    $('playBtn').textContent = 'Play';
    state.simTime = t0 + frac * dur;
    requestRender(false);
  };
  plotCanvas.addEventListener('pointerdown', (e) => {
    plotCanvas.setPointerCapture(e.pointerId);
    scrubbingPlot = true;
    scrubPlotAt(e.clientX);
  });
  plotCanvas.addEventListener('pointermove', (e) => {
    if (scrubbingPlot) scrubPlotAt(e.clientX);
  });
  plotCanvas.addEventListener('pointerup', () => { scrubbingPlot = false; });

  // Export 2x SSAA PNG
  $('pngBtn').addEventListener('click', () => {
    if (!raymarcher || !state.brick) return;
    const { opts } = currentRenderOptions({ ssaa: 2 });
    const dataUrl = raymarcher.capturePngDataUrl(opts);
    const a = document.createElement('a');
    a.href = dataUrl;
    a.download = `${state.activeCase?.id ?? 'laminate-result'}.png`;
    a.click();
    requestRender(false);
  });

  // Copy repro command
  $('copyCmdBtn').addEventListener('click', async () => {
    const cmd = $('reproCmd').textContent;
    if (!cmd) return;
    try {
      await navigator.clipboard.writeText(cmd);
      $('copyCmdBtn').textContent = 'Copied';
      setTimeout(() => { $('copyCmdBtn').textContent = 'Copy'; }, 1400);
    } catch {
      // Fallback ignored
    }
  });

  // Keyboard shortcuts
  window.addEventListener('keydown', (e) => {
    if (e.target.closest('input, select, textarea, button')) return;
    if (e.code === 'Space' && isSpeedSweepCase()) {
      e.preventDefault();
      state.steadyMotion = !state.steadyMotion;
      updateSpeedPanelUI();
      requestRender(false);
    } else if (e.code === 'Space' && state.trace && state.trace.frames.length > 1) {
      e.preventDefault();
      state.playing = !state.playing;
      $('playBtn').textContent = state.playing ? 'Pause' : 'Play';
      requestRender(false);
    } else if (e.code === 'ArrowLeft') {
      stepFrame(-1);
    } else if (e.code === 'ArrowRight') {
      stepFrame(+1);
    }
  });

  new ResizeObserver(() => requestRender(false)).observe(stage);
}

function tick(nowMs) {
  requestAnimationFrame(tick);
  const dt = state.lastFrameMs > 0 ? Math.min(0.1, (nowMs - state.lastFrameMs) / 1000) : 0;
  state.lastFrameMs = nowMs;

  if (isSpeedSweepCase()) {
    if (state.steadyMotion && state.showEnv && !state.dragging && dt > 0) {
      state.envTravelDist += dt * state.wakeSpeedMps;
      state.needsRender = true;
    }
  } else if (state.playing && state.trace && state.trace.frames.length > 1) {
    const dur = traceDuration(state.trace);
    if (dur > 1e-6) {
      const t0 = state.trace.frames[0].t_s;
      state.simTime += dt * state.speed;
      if (state.simTime > t0 + dur) {
        state.simTime = t0 + ((state.simTime - t0) % dur);
      }
      state.needsRender = true;
    }
  }

  if (state.needsRender && state.brick) {
    state.needsRender = false;
    renderOnce();
  }
}

async function init() {
  try {
    raymarcher = new WebGLSdfRaymarcher($('glCanvas'));
    $('gpuBadge').textContent = `WebGL2 · ${raymarcher.rendererInfo.replace(/ANGLE \(([^,]+), ([^)]+)\)/, '$2').slice(0, 36)}`;
  } catch (err) {
    setLoading(false);
    showError(
      `WebGL2 is required for interactive 3D rendering (${err.message ?? err}). ` +
      'You can still inspect the case parameters and run any command locally via lamx.',
    );
    return;
  }

  bindUI();
  requestAnimationFrame(tick);

  try {
    const res = await fetch('results-data/manifest.json?v=18', { cache: 'no-cache' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.manifest = await res.json();
    buildCasePickerAndTable(state.manifest);

    const locked = window.__LOCKED_CASE_ID__ || null;
    const params = new URLSearchParams(window.location.search);
    const requested = locked || params.get('case') || window.location.hash.replace(/^#/, '');
    const initialId = state.manifest.cases.some((c) => c.id === requested)
      ? requested
      : state.manifest.cases[0]?.id;
    await selectCase(initialId, { updateUrl: Boolean(!locked && requested) });
  } catch (err) {
    setLoading(false);
    showError(`Failed to load results-data/manifest.json: ${err.message ?? err}`);
  }
}

init();
