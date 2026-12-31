// Interactive browser controller for the WebGL2 SDF Hull + 6DOF Free-Surface Raymarcher.

import {
  computeLocalBrickBounds,
  createDemoHullBrick,
  loadBrickFromFileMap,
  loadBrickFromUrl,
} from './sdf_brick.js';
import { WebGLSdfRaymarcher } from './raymarch_gl.js';
import {
  generateDemo6DofTrace,
  loadTraceFromFileMap,
  loadTraceFromUrl,
  sampleTraceAtTime,
  traceDuration,
} from './trace_6dof.js';

const $ = (id) => document.getElementById(id);

const state = {
  brick: null,
  adjoint: null,
  trace: null,
  // Playback
  playing: true,
  simTime: 0.0,
  speed: 1.0,
  interpolate: true,
  // Camera
  azimuthDeg: -130.0,
  elevationDeg: 22.0,
  distanceScale: 1.65,
  panOffset: [0, 0, 0],
  cameraMode: 'rest',
  // Render options
  mode: 'shaded',
  quality: 'auto', // 'auto' | '0.65' | '1' | '2'
  showWater: true,
  showLines: false,
  showFloor: false,
  waveAmpScale: 1.0,
  demihullOffset: 0.0,
  sliceAxis: 'y',
  sliceOffset: 0.0,
  dxCutcell: 0.04,
  adjRefMag: 1.0,
  adjGain: 1.0,
  loadReqId: 0,
  // Plot
  plotSeries: 'attitude',
  // Interaction & perf
  dragging: false,
  dragMode: 'orbit',
  lastPtr: [0, 0],
  needsRender: true,
  settleTimer: null,
  settled: false,
  fpsEma: 0,
  lastFrameMs: 0,
  lastRenderMs: 0,
};

let raymarcher = null;

function showError(msg) {
  const el = $('errorBanner');
  if (!msg) {
    el.classList.add('hidden');
    el.textContent = '';
  } else {
    el.textContent = msg;
    el.classList.remove('hidden');
  }
}

function updateBrickControlsFromMeta() {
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
  $('sliceOffVal').textContent = `${state.sliceOffset.toFixed(2)}m`;

  const hRef = Math.min(m.spacing[0], m.spacing[1], m.spacing[2]);
  const dxMin = Math.max(hRef, 0.004 * hullScale);
  const dxMax = Math.max(0.06 * hullScale, dxMin * 4);
  state.dxCutcell = Math.max(dxMin, Math.min(dxMax, 0.018 * hullScale));
  const dxEl = $('dxSlider');
  dxEl.min = dxMin.toFixed(4);
  dxEl.max = dxMax.toFixed(4);
  dxEl.step = ((dxMax - dxMin) / 100).toFixed(4);
  dxEl.value = String(state.dxCutcell);
  $('dxVal').textContent = `${state.dxCutcell.toFixed(3)}m`;

  $('brickInfo').textContent =
    `${m.dims.join('×')} fine (${m.activeBlocks}×${m.blockSize}³ blocks), ` +
    `${m.coarse.dims.join('×')} coarse, h=${(hRef * 1000).toFixed(1)}mm`;
}

function computeAdjointRefMag(adj) {
  if (!adj) return 1.0;
  let maxAbs = 0.0;
  for (const arr of [adj.dPool, adj.dCoarse]) {
    if (!arr) continue;
    for (let i = 0; i < arr.length; i++) {
      const v = Math.abs(arr[i]);
      if (Number.isFinite(v) && v > maxAbs) maxAbs = v;
    }
  }
  return maxAbs > 1e-12 ? Math.max(1e-9, Math.min(1e9, maxAbs)) : 1.0;
}

function selectHasOption(selectEl, val) {
  return Boolean(selectEl && [...selectEl.options].some(o => o.value === val));
}

function applyBrickAndTrace(brick, trace, adjoint = null) {
  state.brick = brick;
  state.adjoint = adjoint;
  state.adjRefMag = computeAdjointRefMag(adjoint);
  state.trace = trace;
  state.demihullOffset = trace?.demihullOffset ?? brick.meta.reference?.demihullOffset ?? 0.0;
  $('demiSlider').value = String(state.demihullOffset);
  $('demiVal').textContent = `${state.demihullOffset.toFixed(2)}m`;

  raymarcher.setBrick(brick, adjoint);
  updateBrickControlsFromMeta();

  const dur = traceDuration(trace);
  state.simTime = trace?.frames?.[0]?.t_s ?? 0.0;
  const slider = $('timeSlider');
  slider.min = String(trace?.frames?.[0]?.t_s ?? 0.0);
  slider.max = String((trace?.frames?.[0]?.t_s ?? 0.0) + Math.max(dur, 1e-4));
  slider.value = String(state.simTime);

  $('sceneTitle').textContent = trace?.name ?? brick.name;
  state.panOffset = [0, 0, 0];
  state.settled = false;
  requestRender(false);
  drawTelemetryPlot();
}

function requestRender(markSettled = false) {
  state.needsRender = true;
  if (!markSettled) {
    state.settled = false;
    if (state.settleTimer) clearTimeout(state.settleTimer);
    if (!state.playing && state.quality === 'auto') {
      state.settleTimer = setTimeout(() => {
        state.settled = true;
        state.needsRender = true;
      }, 160);
    }
  }
}

function computeRenderResolution() {
  const stage = $('canvasStage');
  const rect = stage.getBoundingClientRect();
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
    // Auto: responsive during drag/playback, crisp 2x SSAA when paused & settled
    if (state.dragging) {
      scale = 0.65 * dpr;
    } else if (state.playing) {
      scale = Math.min(dpr, 1.25);
    } else if (state.settled) {
      scale = dpr;
      ssaa = 2;
    } else {
      scale = dpr;
    }
  }

  const width = Math.max(160, Math.round(rect.width * scale));
  const height = Math.max(120, Math.round(rect.height * scale));
  return { width, height, ssaa };
}

function currentRenderOptions(override = {}) {
  const sample = state.trace
    ? sampleTraceAtTime(state.trace, state.simTime, { interpolate: state.interpolate })
    : null;

  const sliceNormal =
    state.sliceAxis === 'x' ? [1, 0, 0] :
    state.sliceAxis === 'z' ? [0, 0, 1] : [0, 1, 0];

  const { width, height, ssaa } = computeRenderResolution();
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
      cg: sample ? sample.cg : [0, 0, 0],
      pivot: sample ? sample.pivot : [0, 0, 0],
      quat: sample ? sample.quat : [1, 0, 0, 0],
      demihullOffset: state.demihullOffset,
      showWater: state.showWater,
      showLines: state.showLines,
      showFloor: state.showFloor,
      waveAmpScale: state.waveAmpScale,
      sliceNormal,
      sliceOffset: state.sliceOffset,
      dxCutcell: state.dxCutcell,
      adjScale: state.mode === 'adjoint'
        ? Math.max(1e-12, state.adjRefMag / Math.max(state.adjGain, 1e-3))
        : 1.0,
      ssaa,
      ...override,
    },
  };
}

function renderOnce(override = {}) {
  if (!raymarcher || !state.brick) return null;
  const t0 = performance.now();
  const { sample, opts } = currentRenderOptions(override);

  if (sample && sample.waveA && state.showWater) {
    raymarcher.setWavePair(
      sample.waveA,
      sample.waveB,
      sample.waveBlend,
      state.trace?.globalMaxAbsEta ?? 0,
    );
  } else {
    raymarcher.clearWave();
  }

  const info = raymarcher.render(opts);
  const dtMs = performance.now() - t0;
  state.lastRenderMs = dtMs;

  if (sample) {
    const [r, p, y] = sample.rpyDeg;
    const [cx, cy, cz] = sample.cg;
    $('timeReadout').textContent = `t=${sample.t_s.toFixed(2)}s · step ${sample.step} (${sample.frameIdx + 1}/${state.trace.frames.length})`;
    $('timeSlider').value = String(sample.t_s);
    const fStr = sample.fx_n != null ? ` · Fx ${sample.fx_n.toFixed(1)}N · Fz ${sample.fz_n.toFixed(1)}N` : '';
    $('dofReadout').textContent =
      `X ${cx >= 0 ? '+' : ''}${cx.toFixed(3)}m · Y ${cy >= 0 ? '+' : ''}${cy.toFixed(3)}m · Z ${cz >= 0 ? '+' : ''}${cz.toFixed(3)}m · ` +
      `Roll ${r >= 0 ? '+' : ''}${r.toFixed(2)}° · Pitch ${p >= 0 ? '+' : ''}${p.toFixed(2)}° · Yaw ${y >= 0 ? '+' : ''}${y.toFixed(2)}°${fStr}`;
  }

  $('hudText').textContent =
    `${opts.width}×${opts.height}${opts.ssaa >= 2 ? ' (2×SSAA)' : ''} · ${state.mode} · ` +
    `az ${state.azimuthDeg.toFixed(0)}° el ${state.elevationDeg.toFixed(0)}° d ${state.distanceScale.toFixed(2)}×`;

  drawTelemetryPlot(sample);
  return info;
}

// ============================================================================
// 6DOF Telemetry Mini-Chart with Linked Click/Drag Playhead
// ============================================================================

function drawTelemetryPlot(activeSample = null) {
  const canvas = $('plotCanvas');
  if (!canvas || !state.trace) return;
  const frames = state.trace.frames;
  if (frames.length < 2) return;

  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(120, Math.round(rect.width * dpr));
  const h = Math.max(50, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, w, h);

  let series;
  if (state.plotSeries === 'translation') {
    const p0 = frames[0].pivot;
    series = [
      { label: 'Surge X', color: '#1d5fa7', vals: frames.map(f => f.cg[0] - p0[0]) },
      { label: 'Sway Y',  color: '#0e7c66', vals: frames.map(f => f.cg[1] - p0[1]) },
      { label: 'Heave Z', color: '#c2410c', vals: frames.map(f => f.cg[2] - p0[2]) },
    ];
  } else if (state.plotSeries === 'forces') {
    series = [
      { label: 'Fx', color: '#1d5fa7', vals: frames.map(f => f.fx_n ?? 0) },
      { label: 'Fz', color: '#c2410c', vals: frames.map(f => f.fz_n ?? 0) },
    ];
  } else {
    series = [
      { label: 'Roll',  color: '#1d5fa7', vals: frames.map(f => f.rpyDeg[0]) },
      { label: 'Pitch', color: '#c2410c', vals: frames.map(f => f.rpyDeg[1]) },
      { label: 'Yaw',   color: '#0e7c66', vals: frames.map(f => f.rpyDeg[2]) },
    ];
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
  const pad = 0.1 * (vMax - vMin);
  vMin -= pad; vMax += pad;

  const t0 = frames[0].t_s;
  const tSpan = Math.max(frames[frames.length - 1].t_s - t0, 1e-6);
  const ml = 6 * dpr, mr = 6 * dpr, mt = 14 * dpr, mb = 6 * dpr;
  const pw = w - ml - mr;
  const ph = h - mt - mb;

  // Zero reference line
  if (vMin < 0 && vMax > 0) {
    const zy = mt + ph * (1 - (0 - vMin) / (vMax - vMin));
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 1 * dpr;
    ctx.beginPath();
    ctx.moveTo(ml, zy);
    ctx.lineTo(ml + pw, zy);
    ctx.stroke();
  }

  for (const s of series) {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 1.4 * dpr;
    ctx.beginPath();
    for (let i = 0; i < frames.length; i++) {
      const x = ml + ((frames[i].t_s - t0) / tSpan) * pw;
      const y = mt + ph * (1 - (s.vals[i] - vMin) / (vMax - vMin));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  // Legend top-left
  ctx.font = `${10 * dpr}px ui-monospace, Menlo, monospace`;
  let lx = ml + 2 * dpr;
  for (const s of series) {
    ctx.fillStyle = s.color;
    ctx.fillText(s.label, lx, 10 * dpr);
    lx += (s.label.length * 6.5 + 10) * dpr;
  }

  // Playhead line
  const curT = activeSample ? activeSample.t_s : state.simTime;
  const px = ml + Math.max(0, Math.min(1, (curT - t0) / tSpan)) * pw;
  ctx.strokeStyle = '#1c2430';
  ctx.lineWidth = 1.25 * dpr;
  ctx.beginPath();
  ctx.moveTo(px, mt);
  ctx.lineTo(px, mt + ph);
  ctx.stroke();
}

// ============================================================================
// Loading Built-in Demos, Repo Validation Bricks, & Drag-and-Drop Files
// ============================================================================

function buildScenarioTrace(brick, scenarioValue) {
  if (scenarioValue === 'calm') {
    const demi = brick.meta.reference?.demihullOffset ?? state.demihullOffset ?? 0;
    const { localMin, localMax } = computeLocalBrickBounds(brick.meta, demi);
    const pivot = [0.5 * (localMin[0] + localMax[0]), 0.5 * (localMin[1] + localMax[1]), 0];
    return {
      name: `${brick.name} — Calm Water (Static)`,
      brickUrl: null,
      pivot,
      demihullOffset: demi,
      globalMaxAbsEta: 0,
      frames: [{
        step: 0, t_s: 0, z_ref: 0, cg: [...pivot], pivot, quat: [1, 0, 0, 0], rpyDeg: [0, 0, 0],
        demihullOffset: demi, wave: null,
      }],
    };
  }
  return generateDemo6DofTrace(brick, scenarioValue, { demihullOffset: brick.meta.reference?.demihullOffset ?? state.demihullOffset ?? 0 });
}

async function loadHullSelection(selValue, scenarioValue) {
  const reqId = ++state.loadReqId;
  showError('');
  try {
    let brick;
    if (selValue.startsWith('demo:')) {
      brick = createDemoHullBrick(selValue.slice(5));
    } else if (selValue.startsWith('repo:')) {
      const name = selValue.slice(5);
      // Relative to /web/sdf-raymarch/ -> /validation/bricks/<name>.json
      brick = await loadBrickFromUrl(`../../validation/bricks/${name}.json`, name);
    } else {
      brick = await loadBrickFromUrl(selValue);
    }
    if (reqId !== state.loadReqId) return;

    const trace = buildScenarioTrace(brick, scenarioValue);
    applyBrickAndTrace(brick, trace, null);
  } catch (err) {
    if (reqId === state.loadReqId) {
      showError(String(err.message ?? err));
    }
  }
}

async function handleDroppedFiles(fileList) {
  showError('');
  const fileMap = new Map();
  for (const f of fileList) {
    const key = f.webkitRelativePath || f.name;
    fileMap.set(key, f);
  }

  try {
    // 1. Detect any Format-v2 SDF brick JSON
    let loadedBrick = null;
    for (const [k, f] of fileMap.entries()) {
      if (!k.toLowerCase().endsWith('.json')) continue;
      if (k.toLowerCase().endsWith('.wave.json') || k.toLowerCase().endsWith('.6dof.json') || k.split('/').pop().toLowerCase() === 'sequence.json' || k.toLowerCase().endsWith('.adjoint.json')) {
        continue;
      }
      const txt = await f.text();
      if (txt.includes('"formatVersion"') || txt.includes('"format_version"')) {
        loadedBrick = await loadBrickFromFileMap(fileMap, k);
        break;
      }
    }

    // 2. Detect optional adjoint JSON
    let loadedAdjoint = state.adjoint;
    for (const [k, f] of fileMap.entries()) {
      if (k.toLowerCase().endsWith('.adjoint.json') || k.toLowerCase().includes('adjoint')) {
        const aj = JSON.parse(await f.text());
        if (aj.d_coarse || aj.dCoarse) {
          loadedAdjoint = {
            dPool: new Float32Array(aj.d_pool ?? aj.dPool ?? []),
            dCoarse: new Float32Array(aj.d_coarse ?? aj.dCoarse ?? []),
          };
          break;
        }
      }
    }

    // 3. Detect 6DOF trace / sequence.json / wave files
    const loadedTrace = await loadTraceFromFileMap(fileMap);

    const brickToUse = loadedBrick ?? state.brick;
    const traceToUse = loadedTrace ?? (loadedBrick ? generateDemo6DofTrace(loadedBrick, $('scenarioSelect').value) : state.trace);
    if (!loadedBrick && !loadedTrace && !loadedAdjoint) {
      showError('No Format-v2 SDF brick (.json + .blocks/.pool/.coarse.bin) or 6DOF trace/wave files found in selection.');
      return;
    }
    applyBrickAndTrace(brickToUse, traceToUse, loadedBrick ? (loadedAdjoint ?? null) : loadedAdjoint);
  } catch (err) {
    showError(String(err.message ?? err));
  }
}

// ============================================================================
// UI Event Wiring & Animation Loop
// ============================================================================

function bindUI() {
  const stage = $('canvasStage');

  stage.addEventListener('pointerdown', (e) => {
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
      const m = state.brick?.meta;
      const scale = m ? Math.max((m.dims[0] - 1) * m.spacing[0], 1.0) : 2.0;
      const panRate = 0.002 * scale * state.distanceScale;
      const az = (state.azimuthDeg * Math.PI) / 180.0;
      // Right vector in horizontal plane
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
    state.azimuthDeg = -130;
    state.elevationDeg = 22;
    state.distanceScale = 1.65;
    state.panOffset = [0, 0, 0];
    requestRender(false);
  });

  // Drag-and-drop files onto canvas
  stage.addEventListener('dragover', (e) => {
    e.preventDefault();
    stage.classList.add('drag-over');
  });
  stage.addEventListener('dragleave', () => stage.classList.remove('drag-over'));
  stage.addEventListener('drop', (e) => {
    e.preventDefault();
    stage.classList.remove('drag-over');
    if (e.dataTransfer?.files?.length) {
      handleDroppedFiles(e.dataTransfer.files);
    }
  });

  $('loadFilesBtn').addEventListener('click', () => $('fileInput').click());
  $('fileInput').addEventListener('change', (e) => {
    if (e.target.files?.length) handleDroppedFiles(e.target.files);
    e.target.value = '';
  });

  $('pngBtn').addEventListener('click', () => {
    const dataUrl = raymarcher.capturePngDataUrl(currentRenderOptions({ ssaa: 2 }).opts);
    const a = document.createElement('a');
    a.href = dataUrl;
    a.download = `${state.brick?.name ?? 'sdf_raymarch'}_${state.mode}.png`;
    a.click();
    requestRender(false);
  });

  $('hullSelect').addEventListener('change', (e) => {
    loadHullSelection(e.target.value, $('scenarioSelect').value);
  });
  $('scenarioSelect').addEventListener('change', (e) => {
    if (!state.brick) return;
    // Preserve current loaded/dropped brick instead of reloading hullSelect preset
    const trace = buildScenarioTrace(state.brick, e.target.value);
    applyBrickAndTrace(state.brick, trace, state.adjoint);
  });

  $('demiSlider').addEventListener('input', (e) => {
    state.demihullOffset = parseFloat(e.target.value);
    $('demiVal').textContent = `${state.demihullOffset.toFixed(2)}m`;
    requestRender(false);
  });

  $('modeSelect').addEventListener('change', (e) => {
    state.mode = e.target.value;
    const needSlice = state.mode === 'cutaway' || state.mode === 'cutcell';
    $('slicePanel').classList.toggle('hidden', !needSlice);
    $('dxRow').classList.toggle('hidden', state.mode !== 'cutcell');
    $('adjRow').classList.toggle('hidden', state.mode !== 'adjoint');
    requestRender(false);
  });

  $('adjGainSlider').addEventListener('input', (e) => {
    state.adjGain = parseFloat(e.target.value);
    $('adjGainVal').textContent = `${state.adjGain.toFixed(1)}x`;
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
  $('linesChk').addEventListener('change', (e) => {
    state.showLines = e.target.checked;
    requestRender(false);
  });
  $('floorChk').addEventListener('change', (e) => {
    state.showFloor = e.target.checked;
    if (state.showFloor && state.showWater) {
      state.showWater = false;
      $('waterChk').checked = false;
    }
    requestRender(false);
  });

  $('waveAmpSlider').addEventListener('input', (e) => {
    state.waveAmpScale = parseFloat(e.target.value);
    $('waveAmpVal').textContent = `${state.waveAmpScale.toFixed(2)}x`;
    requestRender(false);
  });

  $('sliceAxisSelect').addEventListener('change', (e) => {
    state.sliceAxis = e.target.value;
    updateBrickControlsFromMeta();
    requestRender(false);
  });
  $('sliceOffSlider').addEventListener('input', (e) => {
    state.sliceOffset = parseFloat(e.target.value);
    $('sliceOffVal').textContent = `${state.sliceOffset.toFixed(2)}m`;
    requestRender(false);
  });
  $('dxSlider').addEventListener('input', (e) => {
    state.dxCutcell = parseFloat(e.target.value);
    $('dxVal').textContent = `${state.dxCutcell.toFixed(3)}m`;
    requestRender(false);
  });

  $('camModeSelect').addEventListener('change', (e) => {
    state.cameraMode = e.target.value;
    requestRender(false);
  });

  for (const btn of document.querySelectorAll('[data-cam]')) {
    btn.addEventListener('click', () => {
      const [az, el, dist] = btn.dataset.cam.split(',').map(Number);
      state.azimuthDeg = az;
      state.elevationDeg = el;
      state.distanceScale = dist;
      state.panOffset = [0, 0, 0];
      requestRender(false);
    });
  }

  // Timeline controls
  const togglePlay = () => {
    state.playing = !state.playing;
    $('playBtn').textContent = state.playing ? 'Pause' : 'Play';
    requestRender(false);
  };
  $('playBtn').addEventListener('click', togglePlay);

  const stepFrame = (delta) => {
    if (!state.trace || state.trace.frames.length === 0) return;
    state.playing = false;
    $('playBtn').textContent = 'Play';
    const cur = sampleTraceAtTime(state.trace, state.simTime, { interpolate: false });
    const nextIdx = (cur.frameIdx + delta + state.trace.frames.length) % state.trace.frames.length;
    state.simTime = state.trace.frames[nextIdx].t_s;
    requestRender(false);
  };
  $('stepBackBtn').addEventListener('click', () => stepFrame(-1));
  $('stepFwdBtn').addEventListener('click', () => stepFrame(1));

  $('speedSelect').addEventListener('change', (e) => {
    state.speed = parseFloat(e.target.value);
  });
  $('interpChk').addEventListener('change', (e) => {
    state.interpolate = e.target.checked;
    requestRender(false);
  });
  $('timeSlider').addEventListener('input', (e) => {
    state.simTime = parseFloat(e.target.value);
    requestRender(false);
  });

  $('plotSeriesSelect').addEventListener('change', (e) => {
    state.plotSeries = e.target.value;
    drawTelemetryPlot();
  });

  // Click/drag on telemetry plot to scrub 6DOF trace playhead
  const plotCanvas = $('plotCanvas');
  let plotDragging = false;
  const scrubPlot = (e) => {
    if (!state.trace || state.trace.frames.length < 2) return;
    const rect = plotCanvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1)));
    const t0 = state.trace.frames[0].t_s;
    state.simTime = t0 + frac * traceDuration(state.trace);
    requestRender(false);
  };
  plotCanvas.addEventListener('pointerdown', (e) => { plotDragging = true; scrubPlot(e); });
  window.addEventListener('pointermove', (e) => { if (plotDragging) scrubPlot(e); });
  window.addEventListener('pointerup', () => { plotDragging = false; });

  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
    if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
    else if (e.code === 'ArrowLeft') { e.preventDefault(); stepFrame(-1); }
    else if (e.code === 'ArrowRight') { e.preventDefault(); stepFrame(1); }
  });

  window.addEventListener('resize', () => requestRender(false));
}

function startLoop() {
  let prevTs = performance.now();
  const tick = (now) => {
    const dtSec = Math.min(0.1, Math.max(0, (now - prevTs) / 1000.0));
    prevTs = now;

    if (state.playing && state.trace && state.trace.frames.length > 1) {
      const t0 = state.trace.frames[0].t_s;
      const dur = traceDuration(state.trace);
      if (dur > 1e-6) {
        state.simTime += dtSec * state.speed;
        if (state.simTime > t0 + dur) {
          state.simTime = t0 + ((state.simTime - t0) % dur);
        }
        state.needsRender = true;
      }
    }

    if (state.needsRender) {
      state.needsRender = false;
      renderOnce();
      if (state.playing && dtSec > 1e-4) {
        const instFps = 1.0 / dtSec;
        state.fpsEma = state.fpsEma === 0 ? instFps : (0.85 * state.fpsEma + 0.15 * instFps);
        $('perfBadge').textContent = `${state.fpsEma.toFixed(0)} fps`;
      } else {
        $('perfBadge').textContent = state.playing ? 'running' : 'paused';
      }
    }

    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

async function init() {
  bindUI();
  try {
    raymarcher = new WebGLSdfRaymarcher($('glCanvas'));
    const rawGpu = raymarcher.rendererInfo;
    const mGpu = rawGpu.match(/Renderer:\s*([^,)]+)/i) || rawGpu.match(/ANGLE\s*\([^,]+,\s*([^,)]+)/i);
    $('gpuBadge').textContent = `WebGL2 · ${(mGpu ? mGpu[1] : rawGpu).trim().slice(0, 28)}`;
  } catch (err) {
    showError(String(err.message ?? err));
    return;
  }

  // Expose automation/debug hook for scripted tests & inspection
  window.__sdfViewer = {
    state,
    raymarcher,
    renderOnce,
    loadHullSelection,
    loadBrickFromUrl,
    loadTraceFromUrl,
    applyBrickAndTrace,
    setReady: false,
  };

  // Support URL query parameters: ?brick=...&trace=...&scenario=...&mode=...&t=...&az=...&el=...&dist=...&paused=1&ssaa=2
  const qs = new URLSearchParams(window.location.search);
  if (qs.has('mode')) {
    state.mode = qs.get('mode');
    if (selectHasOption($('modeSelect'), state.mode)) $('modeSelect').value = state.mode;
    const needSlice = state.mode === 'cutaway' || state.mode === 'cutcell';
    $('slicePanel').classList.toggle('hidden', !needSlice);
    $('dxRow').classList.toggle('hidden', state.mode !== 'cutcell');
    $('adjRow').classList.toggle('hidden', state.mode !== 'adjoint');
  }
  if (qs.has('az')) state.azimuthDeg = parseFloat(qs.get('az'));
  if (qs.has('el')) state.elevationDeg = parseFloat(qs.get('el'));
  if (qs.has('dist')) state.distanceScale = parseFloat(qs.get('dist'));
  if (qs.has('water')) { state.showWater = qs.get('water') !== '0'; $('waterChk').checked = state.showWater; }
  if (qs.has('lines')) { state.showLines = qs.get('lines') === '1'; $('linesChk').checked = state.showLines; }
  if (qs.has('floor')) { state.showFloor = qs.get('floor') === '1'; $('floorChk').checked = state.showFloor; }
  if (qs.has('wave_amp')) {
    state.waveAmpScale = parseFloat(qs.get('wave_amp'));
    $('waveAmpSlider').value = String(state.waveAmpScale);
    $('waveAmpVal').textContent = `${state.waveAmpScale.toFixed(2)}x`;
  }
  if (qs.has('ssaa')) {
    state.quality = qs.get('ssaa') === '2' ? '2' : '1';
    $('resSelect').value = state.quality;
  }
  if (qs.get('paused') === '1') {
    state.playing = false;
    $('playBtn').textContent = 'Play';
  }

  const scenario = qs.get('scenario') ?? 'oblique-waves';
  if (selectHasOption($('scenarioSelect'), scenario)) {
    $('scenarioSelect').value = scenario;
  }

  try {
    if (qs.has('trace')) {
      const trace = await loadTraceFromUrl(qs.get('trace'));
      const brickUrl = qs.get('brick') ?? trace.brickUrl;
      const brick = brickUrl ? await loadBrickFromUrl(brickUrl) : createDemoHullBrick('wigley');
      applyBrickAndTrace(brick, trace, null);
    } else if (qs.has('brick')) {
      const bParam = qs.get('brick');
      if (selectHasOption($('hullSelect'), bParam)) {
        $('hullSelect').value = bParam;
      }
      await loadHullSelection(bParam, scenario);
    } else {
      await loadHullSelection('demo:wigley', scenario);
    }
    if (qs.has('t')) {
      state.simTime = parseFloat(qs.get('t'));
    }
    if (qs.has('slice_axis')) {
      state.sliceAxis = qs.get('slice_axis');
      $('sliceAxisSelect').value = state.sliceAxis;
      updateBrickControlsFromMeta();
    }
    if (qs.has('slice_offset')) {
      state.sliceOffset = parseFloat(qs.get('slice_offset'));
      $('sliceOffSlider').value = String(state.sliceOffset);
      $('sliceOffVal').textContent = `${state.sliceOffset.toFixed(2)}m`;
    }
    renderOnce();
    window.__sdfViewer.setReady = true;
  } catch (err) {
    showError(String(err.message ?? err));
  }

  startLoop();
}

init();
