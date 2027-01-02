// Time-stepped 6DOF simulation trace loader, quaternion SLERP / free-surface interpolator,
// and coupled 6DOF seakeeping + Kelvin wake synthetic trace generator.
//
// Supports:
//   1. Unified 6DOF trace bundle (`laminate_6dof_trace_v1`: `.6dof.json` + optional packed `waves.bin`
//      or per-frame `step_XXXXX.wave.json` + `.wave.bin`).
//   2. Native `lamx` CFD snapshot sequences (`sequence.json` v1 + `step_XXXXX.wave.json/.wave.bin`).
//   3. Standalone steady `WaveFieldArtifact` (`.wave.json` + `.wave.bin`).
//   4. Built-in coupled 6DOF seakeeping scenarios for instant zero-setup browser testing.

import { computeLocalBrickBounds, fetchArrayBufferMaybeGzip, quatRotateVec } from './sdf_brick.js';

const DEG2RAD = Math.PI / 180.0;
const RAD2DEG = 180.0 / Math.PI;
const G = 9.81;

// ============================================================================
// Quaternion & Euler ZYX Helpers (matching `lam-hullwave/src/seakeeping_td.rs`)
// ============================================================================

export function quatNormalize(q) {
  const n = Math.hypot(q[0], q[1], q[2], q[3]);
  return n > 1e-12 ? [q[0] / n, q[1] / n, q[2] / n, q[3] / n] : [1, 0, 0, 0];
}

/**
 * Intrinsic ZYX (yaw-pitch-roll) Euler angles [roll, pitch, yaw] in radians -> unit quaternion [w, x, y, z].
 */
export function eulerZyxToQuat(rollRad, pitchRad, yawRad) {
  const cr = Math.cos(0.5 * rollRad), sr = Math.sin(0.5 * rollRad);
  const cp = Math.cos(0.5 * pitchRad), sp = Math.sin(0.5 * pitchRad);
  const cy = Math.cos(0.5 * yawRad), sy = Math.sin(0.5 * yawRad);
  return quatNormalize([
    cr * cp * cy + sr * sp * sy,
    sr * cp * cy - cr * sp * sy,
    cr * sp * cy + sr * cp * sy,
    cr * cp * sy - sr * sp * cy,
  ]);
}

/**
 * Unit quaternion [w, x, y, z] -> [rollDeg, pitchDeg, yawDeg] (ZYX convention).
 */
export function quatToEulerZyxDeg(qIn) {
  const [w, x, y, z] = quatNormalize(qIn);
  const sinr = 2.0 * (w * x + y * z);
  const cosr = 1.0 - 2.0 * (x * x + y * y);
  const roll = Math.atan2(sinr, cosr);

  const sinp = Math.max(-1.0, Math.min(1.0, 2.0 * (w * y - z * x)));
  const pitch = Math.asin(sinp);

  const siny = 2.0 * (w * z + x * y);
  const cosy = 1.0 - 2.0 * (y * y + z * z);
  const yaw = Math.atan2(siny, cosy);

  return [roll * RAD2DEG, pitch * RAD2DEG, yaw * RAD2DEG];
}

/**
 * Shortest-path spherical linear interpolation between unit quaternions q0 and q1.
 */
export function quatSlerp(q0, q1, t) {
  const a = quatNormalize(q0);
  let b = quatNormalize(q1);
  let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  if (dot < 0.0) {
    dot = -dot;
    b = [-b[0], -b[1], -b[2], -b[3]];
  }
  if (dot > 0.9995) {
    return quatNormalize([
      a[0] + t * (b[0] - a[0]),
      a[1] + t * (b[1] - a[1]),
      a[2] + t * (b[2] - a[2]),
      a[3] + t * (b[3] - a[3]),
    ]);
  }
  const theta = Math.acos(Math.max(-1.0, Math.min(1.0, dot)));
  const invSin = 1.0 / Math.sin(theta);
  const s0 = Math.sin((1.0 - t) * theta) * invSin;
  const s1 = Math.sin(t * theta) * invSin;
  return [
    s0 * a[0] + s1 * b[0],
    s0 * a[1] + s1 * b[1],
    s0 * a[2] + s1 * b[2],
    s0 * a[3] + s1 * b[3],
  ];
}

// ============================================================================
// WaveFieldArtifact Parsing & Bilinear Reference Evaluation
// ============================================================================

export function parseWaveField(meta, binBuffer, key = null) {
  const format = meta.format ?? 'laminate_wave_field_v1';
  if (format !== 'laminate_wave_field_v1') {
    throw new Error(`Unsupported wave field format "${format}" (expected laminate_wave_field_v1)`);
  }
  const nx = Number(meta.nx);
  const ny = Number(meta.ny);
  const eta = binBuffer instanceof Float32Array ? binBuffer : new Float32Array(binBuffer);
  if (eta.length !== nx * ny) {
    throw new Error(`WaveField eta length ${eta.length} != ${nx}*${ny}`);
  }
  let maxAbs = Number(meta.max_abs_eta ?? meta.maxAbsEta ?? 0);
  if (!Number.isFinite(maxAbs) || maxAbs <= 0) {
    maxAbs = 0;
    for (let i = 0; i < eta.length; i++) {
      const a = Math.abs(eta[i]);
      if (a > maxAbs) maxAbs = a;
    }
  }
  return {
    name: meta.name ?? 'wave',
    nx,
    ny,
    origin: [Number(meta.origin[0]), Number(meta.origin[1])],
    spacing: [Number(meta.spacing[0]), Number(meta.spacing[1])],
    symY: Boolean(meta.sym_y ?? meta.symY ?? false),
    maxAbsEta: maxAbs,
    eta,
    key: key ?? eta,
  };
}

/**
 * Exact CPU/JS reference evaluation matching `waveGridPrep` + `waveBilinearEval` in `sdf_raymarch.lam`.
 */
export function sampleWaveEtaCpu(wave, x, y, ampScale = 1.0) {
  if (!wave || wave.nx < 2 || wave.ny < 2) return 0.0;
  const { nx, ny, origin, spacing, symY, eta } = wave;
  const yEff = symY ? Math.abs(y - origin[1]) + origin[1] : y;
  const maxX = nx - 1;
  const maxY = ny - 1;
  const ux = (x - origin[0]) / Math.max(spacing[0], 1e-6);
  const uy = (yEff - origin[1]) / Math.max(spacing[1], 1e-6);
  if (ux < 0.0 || ux > maxX || uy < 0.0 || uy > maxY) return 0.0;

  const uxC = Math.max(0.0, Math.min(maxX, ux));
  const uyC = Math.max(0.0, Math.min(maxY, uy));
  const ix0 = Math.max(0, Math.min(nx - 2, Math.floor(uxC)));
  const iy0 = Math.max(0, Math.min(ny - 2, Math.floor(uyC)));
  const fx = Math.max(0.0, Math.min(1.0, uxC - ix0));
  const fy = Math.max(0.0, Math.min(1.0, uyC - iy0));

  const smooth01 = (v) => {
    const t = Math.max(0.0, Math.min(1.0, v));
    return t * t * (3.0 - 2.0 * t);
  };
  const txLo = smooth01(uxC / Math.max(0.10 * maxX, 1.0));
  const txHi = smooth01((maxX - uxC) / Math.max(0.10 * maxX, 1.0));
  const tyLo = symY ? 1.0 : smooth01(uyC / Math.max(0.10 * maxY, 1.0));
  const tyHi = smooth01((maxY - uyC) / Math.max(0.10 * maxY, 1.0));
  const edgeW = txLo * txHi * tyLo * tyHi;

  const i00 = ix0 * ny + iy0;
  const i10 = (ix0 + 1) * ny + iy0;
  const v00 = eta[i00], v10 = eta[i10], v01 = eta[i00 + 1], v11 = eta[i10 + 1];
  const a = v00 + (v10 - v00) * fx;
  const b = v01 + (v11 - v01) * fx;
  return (a + (b - a) * fy) * edgeW * ampScale;
}

// ============================================================================
// Trace Frame Normalization & Loading (URL + FileMap)
// ============================================================================

function normalizeFramePose(f, idx, defaultPivot, defaultDemi) {
  const cg = Array.isArray(f.cg) && f.cg.length >= 3
    ? [Number(f.cg[0]) || 0, Number(f.cg[1]) || 0, Number(f.cg[2]) || 0]
    : [Number(f.surge_m ?? f.x ?? 0) || 0, Number(f.sway_m ?? f.y ?? 0) || 0, Number(f.heave_m ?? f.z ?? 0) || 0];

  const pivot = Array.isArray(f.pivot) && f.pivot.length >= 3
    ? [Number(f.pivot[0]) || 0, Number(f.pivot[1]) || 0, Number(f.pivot[2]) || 0]
    : [...defaultPivot];

  let quat;
  if (Array.isArray(f.quat) && f.quat.length === 4) {
    quat = quatNormalize(f.quat.map(Number));
  } else if (Array.isArray(f.rpy_rad) && f.rpy_rad.length === 3) {
    quat = eulerZyxToQuat(Number(f.rpy_rad[0]) || 0, Number(f.rpy_rad[1]) || 0, Number(f.rpy_rad[2]) || 0);
  } else if (Array.isArray(f.rpy_deg) && f.rpy_deg.length === 3) {
    quat = eulerZyxToQuat(
      (Number(f.rpy_deg[0]) || 0) * DEG2RAD,
      (Number(f.rpy_deg[1]) || 0) * DEG2RAD,
      (Number(f.rpy_deg[2]) || 0) * DEG2RAD,
    );
  } else {
    const roll = Number(f.roll_rad ?? (f.roll_deg != null ? f.roll_deg * DEG2RAD : 0)) || 0;
    const pitch = Number(f.pitch_rad ?? (f.pitch_deg != null ? f.pitch_deg * DEG2RAD : 0)) || 0;
    const yaw = Number(f.yaw_rad ?? (f.yaw_deg != null ? f.yaw_deg * DEG2RAD : 0)) || 0;
    quat = eulerZyxToQuat(roll, pitch, yaw);
  }

  const rpyDeg = quatToEulerZyxDeg(quat);
  return {
    step: Number(f.step ?? idx),
    t_s: Number(f.t_s ?? f.t ?? idx * 0.1),
    z_ref: Number(f.z_ref ?? 0),
    cg,
    pivot,
    quat,
    rpyDeg,
    demihullOffset: Number(f.demihullOffset ?? f.demihull_offset ?? defaultDemi) || 0,
    fx_n: f.fx_n != null ? Number(f.fx_n) : null,
    fy_n: f.fy_n != null ? Number(f.fy_n) : null,
    fz_n: f.fz_n != null ? Number(f.fz_n) : null,
    mx_nm: f.mx_nm != null ? Number(f.mx_nm) : null,
    my_nm: f.my_nm != null ? Number(f.my_nm) : null,
    mz_nm: f.mz_nm != null ? Number(f.mz_nm) : null,
    courseYawRad: f.courseYawRad != null ? Number(f.courseYawRad) : (f.course_yaw_rad != null ? Number(f.course_yaw_rad) : null),
    shipXY: Array.isArray(f.shipXY) && f.shipXY.length >= 2
      ? [Number(f.shipXY[0]) || 0, Number(f.shipXY[1]) || 0]
      : (Array.isArray(f.ship_xy) && f.ship_xy.length >= 2
        ? [Number(f.ship_xy[0]) || 0, Number(f.ship_xy[1]) || 0]
        : null),
    max_co: f.max_co != null ? Number(f.max_co) : null,
    wave_json: f.wave_json ?? f.waveJson ?? null,
    wave: null,
    vol: null,
  };
}

function dirOf(urlOrPath) {
  const idx = urlOrPath.lastIndexOf('/');
  return idx >= 0 ? urlOrPath.slice(0, idx + 1) : '';
}

function resolveRelative(baseDir, rel) {
  if (!rel) return null;
  if (/^https?:\/\//i.test(rel) || rel.startsWith('/')) return rel;
  return baseDir + rel;
}

/**
 * Loads a standalone WaveFieldArtifact from `.wave.json` + `.wave.bin` (or `.wave.bin.gz`).
 */
export async function loadWaveFieldFromUrl(waveJsonUrl) {
  const res = await fetch(waveJsonUrl);
  if (!res.ok) throw new Error(`Failed fetching wave metadata ${waveJsonUrl}: ${res.status}`);
  const meta = await res.json();
  const binUrl = resolveRelative(dirOf(waveJsonUrl), meta.eta_file);
  const buf = await fetchArrayBufferMaybeGzip(binUrl, 'wave binary');
  return parseWaveField(meta, buf, waveJsonUrl);
}

/**
 * Loads a time-stepped 6DOF simulation trace from URL:
 *   - `laminate_6dof_trace_v1` (`.6dof.json` + optional packed `wavesBin` or per-frame `wave_json`)
 *   - `lamx` `sequence.json` (version 1 + per-frame `wave_json`)
 *   - single `.wave.json` (steady 1-frame trace)
 */
export async function loadTraceFromUrl(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed fetching trace ${url}: ${res.status}`);
  const json = await res.json();
  const qIdx = url.indexOf('?');
  const qs = qIdx >= 0 ? url.slice(qIdx) : '';
  const baseDir = dirOf(qIdx >= 0 ? url.slice(0, qIdx) : url);

  // Case A: Single standalone WaveFieldArtifact
  if (json.format === 'laminate_wave_field_v1') {
    const binUrl = resolveRelative(baseDir, json.eta_file) + qs;
    const buf = await fetchArrayBufferMaybeGzip(binUrl, 'wave binary');
    const wf = parseWaveField(json, buf, url);
    return {
      name: wf.name,
      brickUrl: null,
      pivot: [0, 0, 0],
      demihullOffset: 0,
      globalMaxAbsEta: wf.maxAbsEta,
      frames: [{
        ...normalizeFramePose({ step: 0, t_s: 0 }, 0, [0, 0, 0], 0),
        wave: wf,
      }],
    };
  }

  // Case B: `laminate_6dof_trace_v1` or `lamx` `sequence.json`
  if (!Array.isArray(json.frames) || json.frames.length === 0) {
    throw new Error(`Trace ${url} contains no frames`);
  }
  const defaultPivot = Array.isArray(json.pivot) ? json.pivot.map(Number) : [0, 0, 0];
  const defaultDemi = Number(json.demihullOffset ?? json.demihull_offset ?? 0) || 0;
  const frames = json.frames.map((f, i) => normalizeFramePose(f, i, defaultPivot, defaultDemi));
  let globalMaxAbsEta = Number(json.waveGrid?.maxAbsEta ?? json.wave_max_amp_ref ?? 0) || 0;

  // Packed contiguous wavesBin (fast single HTTP fetch, raw or .gz)
  if (json.waveGrid && json.waveGrid.wavesBin) {
    const wg = json.waveGrid;
    const binUrl = resolveRelative(baseDir, wg.wavesBin) + qs;
    const allFloats = new Float32Array(await fetchArrayBufferMaybeGzip(binUrl, 'packed wavesBin'));
    const nx = Number(wg.nx);
    const ny = Number(wg.ny);
    const stride = nx * ny;
    for (let i = 0; i < frames.length; i++) {
      if ((i + 1) * stride <= allFloats.length) {
        const slice = allFloats.subarray(i * stride, (i + 1) * stride);
        let fMax = 0;
        for (let k = 0; k < slice.length; k++) {
          const a = Math.abs(slice[k]);
          if (a > fMax) fMax = a;
        }
        if (fMax > globalMaxAbsEta) globalMaxAbsEta = fMax;
        frames[i].wave = {
          name: `${json.name ?? 'trace'}_f${i}`,
          nx,
          ny,
          origin: [Number(wg.origin[0]), Number(wg.origin[1])],
          spacing: [Number(wg.spacing[0]), Number(wg.spacing[1])],
          symY: Boolean(wg.symY ?? wg.sym_y ?? false),
          maxAbsEta: fMax,
          eta: slice,
          key: `${binUrl}#${i}`,
        };
      }
    }
  } else {
    // Per-frame `.wave.json` + `.wave.bin` (loaded in parallel batches)
    const batchSize = 8;
    for (let start = 0; start < frames.length; start += batchSize) {
      const batch = frames.slice(start, start + batchSize);
      await Promise.all(batch.map(async (fr) => {
        if (!fr.wave_json) return;
        const wUrl = resolveRelative(baseDir, fr.wave_json);
        const wf = await loadWaveFieldFromUrl(wUrl);
        fr.wave = wf;
        if (wf.maxAbsEta > globalMaxAbsEta) globalMaxAbsEta = wf.maxAbsEta;
      }));
    }
  }

  // Optional packed 3D CFD scalar volume (R8 uint8 per frame, raw or .gz)
  if (json.volGrid && json.volGrid.volBin) {
    const vg = json.volGrid;
    const volUrl = resolveRelative(baseDir, vg.volBin) + qs;
    const allBytes = new Uint8Array(await fetchArrayBufferMaybeGzip(volUrl, 'packed volBin'));
    const nx = Number(vg.nx);
    const ny = Number(vg.ny);
    const nz = Number(vg.nz);
    const stride = nx * ny * nz;
    const origin = [Number(vg.origin[0]), Number(vg.origin[1]), Number(vg.origin[2])];
    const spacing = [Number(vg.spacing[0]), Number(vg.spacing[1]), Number(vg.spacing[2])];
    for (let i = 0; i < frames.length; i++) {
      if ((i + 1) * stride <= allBytes.length) {
        frames[i].vol = {
          nx,
          ny,
          nz,
          origin,
          spacing,
          data: allBytes.subarray(i * stride, (i + 1) * stride),
          key: `${volUrl}#${i}`,
        };
      }
    }
  }

  return {
    name: json.name ?? url.split('/').pop(),
    brickUrl: json.brick ? resolveRelative(baseDir, json.brick) : null,
    pivot: defaultPivot,
    demihullOffset: defaultDemi,
    globalMaxAbsEta,
    volGrid: json.volGrid ?? null,
    frames,
  };
}

/**
 * Loads a trace (or standalone wave field) from a browser drag-and-drop / file picker Map<path, File>.
 */
export async function loadTraceFromFileMap(fileMap) {
  const findByName = (name) => {
    if (fileMap.has(name)) return fileMap.get(name);
    const tail = name.split('/').pop();
    for (const [k, v] of fileMap.entries()) {
      if (k.split('/').pop() === tail) return v;
    }
    return null;
  };

  // Prefer .6dof.json, then sequence.json, then standalone .wave.json
  let traceFile = null;
  let traceKey = null;
  for (const [k, f] of fileMap.entries()) {
    const low = k.toLowerCase();
    if (low.endsWith('.6dof.json') || low.endsWith('trace.json')) {
      traceFile = f; traceKey = k; break;
    }
  }
  if (!traceFile) {
    for (const [k, f] of fileMap.entries()) {
      if (k.split('/').pop().toLowerCase() === 'sequence.json') {
        traceFile = f; traceKey = k; break;
      }
    }
  }
  if (!traceFile) {
    // Check for one or more `.wave.json` files
    const waveEntries = [...fileMap.entries()]
      .filter(([k]) => k.toLowerCase().endsWith('.wave.json'))
      .sort((a, b) => a[0].localeCompare(b[0], undefined, { numeric: true }));
    if (waveEntries.length === 0) return null;

    let globalMaxAbsEta = 0;
    const frames = [];
    for (let i = 0; i < waveEntries.length; i++) {
      const [wk, wfFile] = waveEntries[i];
      const meta = JSON.parse(await wfFile.text());
      const binFile = findByName(meta.eta_file);
      if (!binFile) throw new Error(`Missing wave binary "${meta.eta_file}" referenced by ${wk}`);
      const wf = parseWaveField(meta, await binFile.arrayBuffer(), wk);
      if (wf.maxAbsEta > globalMaxAbsEta) globalMaxAbsEta = wf.maxAbsEta;
      frames.push({
        ...normalizeFramePose({ step: i, t_s: i * 0.1 }, i, [0, 0, 0], 0),
        wave: wf,
      });
    }
    return {
      name: waveEntries[0][0].split('/').pop(),
      brickUrl: null,
      pivot: [0, 0, 0],
      demihullOffset: 0,
      globalMaxAbsEta,
      frames,
    };
  }

  const json = JSON.parse(await traceFile.text());
  if (!Array.isArray(json.frames) || json.frames.length === 0) {
    throw new Error(`Trace file ${traceKey} contains zero frames`);
  }
  const defaultPivot = Array.isArray(json.pivot) ? json.pivot.map(Number) : [0, 0, 0];
  const defaultDemi = Number(json.demihullOffset ?? json.demihull_offset ?? 0) || 0;
  const frames = json.frames.map((f, i) => normalizeFramePose(f, i, defaultPivot, defaultDemi));
  let globalMaxAbsEta = Number(json.waveGrid?.maxAbsEta ?? json.wave_max_amp_ref ?? 0) || 0;

  if (json.waveGrid && json.waveGrid.wavesBin) {
    const wg = json.waveGrid;
    const binFile = findByName(wg.wavesBin);
    if (!binFile) throw new Error(`Missing packed wave binary "${wg.wavesBin}"`);
    const allFloats = new Float32Array(await binFile.arrayBuffer());
    const nx = Number(wg.nx), ny = Number(wg.ny), stride = nx * ny;
    for (let i = 0; i < frames.length; i++) {
      if ((i + 1) * stride <= allFloats.length) {
        const slice = allFloats.subarray(i * stride, (i + 1) * stride);
        let fMax = 0;
        for (let k = 0; k < slice.length; k++) {
          const a = Math.abs(slice[k]);
          if (a > fMax) fMax = a;
        }
        if (fMax > globalMaxAbsEta) globalMaxAbsEta = fMax;
        frames[i].wave = {
          name: `${json.name ?? 'trace'}_f${i}`,
          nx,
          ny,
          origin: [Number(wg.origin[0]), Number(wg.origin[1])],
          spacing: [Number(wg.spacing[0]), Number(wg.spacing[1])],
          symY: Boolean(wg.symY ?? wg.sym_y ?? false),
          maxAbsEta: fMax,
          eta: slice,
          key: `${traceKey}#${i}`,
        };
      }
    }
  } else {
    for (const fr of frames) {
      if (!fr.wave_json) continue;
      const wFile = findByName(fr.wave_json);
      if (!wFile) continue;
      const meta = JSON.parse(await wFile.text());
      const binFile = findByName(meta.eta_file);
      if (!binFile) continue;
      const wf = parseWaveField(meta, await binFile.arrayBuffer(), fr.wave_json);
      fr.wave = wf;
      if (wf.maxAbsEta > globalMaxAbsEta) globalMaxAbsEta = wf.maxAbsEta;
    }
  }

  if (json.volGrid && json.volGrid.volBin) {
    const vg = json.volGrid;
    const volFile = findByName(vg.volBin);
    if (volFile) {
      const allBytes = new Uint8Array(await volFile.arrayBuffer());
      const nx = Number(vg.nx);
      const ny = Number(vg.ny);
      const nz = Number(vg.nz);
      const stride = nx * ny * nz;
      const origin = [Number(vg.origin[0]), Number(vg.origin[1]), Number(vg.origin[2])];
      const spacing = [Number(vg.spacing[0]), Number(vg.spacing[1]), Number(vg.spacing[2])];
      for (let i = 0; i < frames.length; i++) {
        if ((i + 1) * stride <= allBytes.length) {
          frames[i].vol = {
            nx,
            ny,
            nz,
            origin,
            spacing,
            data: allBytes.subarray(i * stride, (i + 1) * stride),
            key: `${traceKey}#vol#${i}`,
          };
        }
      }
    }
  }

  return {
    name: json.name ?? traceKey.split('/').pop(),
    brickUrl: null,
    pivot: defaultPivot,
    demihullOffset: defaultDemi,
    globalMaxAbsEta,
    volGrid: json.volGrid ?? null,
    frames,
  };
}

// ============================================================================
// Trace Sampling & Temporal Interpolation
// ============================================================================

export function traceDuration(trace) {
  if (!trace || trace.frames.length < 2) return 0.0;
  return Math.max(0.0, trace.frames[trace.frames.length - 1].t_s - trace.frames[0].t_s);
}

/**
 * Samples a 6DOF simulation trace at arbitrary time `tSec` (or fractional frame index),
 * returning smoothly interpolated 6DOF pose (CG lerp + quaternion SLERP) and consecutive
 * free-surface wave textures (waveA, waveB, waveBlend) for 60fps WebGL playback.
 */
export function sampleTraceAtTime(trace, tSec, { interpolate = true } = {}) {
  const frames = trace.frames;
  const n = frames.length;
  if (n === 0) return null;
  if (n === 1) {
    const f = frames[0];
    return {
      frameIdx: 0,
      nextIdx: 0,
      alpha: 0.0,
      step: f.step,
      t_s: f.t_s,
      cg: f.cg,
      pivot: f.pivot,
      quat: f.quat,
      rpyDeg: f.rpyDeg,
      demihullOffset: f.demihullOffset,
      waveA: f.wave,
      waveB: null,
      waveBlend: 0.0,
      volA: f.vol ?? null,
      volB: null,
      volBlend: 0.0,
      fx_n: f.fx_n, fy_n: f.fy_n, fz_n: f.fz_n,
      mx_nm: f.mx_nm, my_nm: f.my_nm, mz_nm: f.mz_nm,
      courseYawRad: f.courseYawRad ?? null,
      shipXY: f.shipXY ?? null,
    };
  }

  const t0 = frames[0].t_s;
  const tEnd = frames[n - 1].t_s;
  const tc = Math.max(t0, Math.min(tEnd, tSec));

  // Binary search for segment [lo, lo + 1] containing tc
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t_s <= tc) lo = mid;
    else hi = mid;
  }
  const fA = frames[lo];
  const fB = frames[Math.min(lo + 1, n - 1)];
  const dt = fB.t_s - fA.t_s;
  const rawAlpha = dt > 1e-9 ? Math.max(0.0, Math.min(1.0, (tc - fA.t_s) / dt)) : 0.0;
  const alpha = interpolate ? rawAlpha : (rawAlpha >= 0.5 ? 1.0 : 0.0);

  if (alpha <= 1e-6) {
    return {
      frameIdx: lo,
      nextIdx: lo,
      alpha: 0.0,
      step: fA.step,
      t_s: fA.t_s,
      cg: fA.cg,
      pivot: fA.pivot,
      quat: fA.quat,
      rpyDeg: fA.rpyDeg,
      demihullOffset: fA.demihullOffset,
      waveA: fA.wave,
      waveB: null,
      waveBlend: 0.0,
      volA: fA.vol ?? null,
      volB: null,
      volBlend: 0.0,
      fx_n: fA.fx_n, fy_n: fA.fy_n, fz_n: fA.fz_n,
      mx_nm: fA.mx_nm, my_nm: fA.my_nm, mz_nm: fA.mz_nm,
      courseYawRad: fA.courseYawRad ?? null,
      shipXY: fA.shipXY ?? null,
    };
  }

  const lerp = (a, b) => a + (b - a) * alpha;
  const lerpOpt = (a, b) => (a != null && b != null ? lerp(a, b) : (a ?? b ?? null));
  const cg = [lerp(fA.cg[0], fB.cg[0]), lerp(fA.cg[1], fB.cg[1]), lerp(fA.cg[2], fB.cg[2])];
  const pivot = [lerp(fA.pivot[0], fB.pivot[0]), lerp(fA.pivot[1], fB.pivot[1]), lerp(fA.pivot[2], fB.pivot[2])];
  const quat = quatSlerp(fA.quat, fB.quat, alpha);
  const rpyDeg = quatToEulerZyxDeg(quat);

  return {
    frameIdx: lo,
    nextIdx: Math.min(lo + 1, n - 1),
    alpha,
    step: Math.round(lerp(fA.step, fB.step)),
    t_s: tc,
    cg,
    pivot,
    quat,
    rpyDeg,
    demihullOffset: lerp(fA.demihullOffset, fB.demihullOffset),
    waveA: fA.wave,
    waveB: fB.wave,
    waveBlend: alpha,
    volA: fA.vol ?? null,
    volB: fB.vol ?? null,
    volBlend: alpha,
    fx_n: lerpOpt(fA.fx_n, fB.fx_n),
    fy_n: lerpOpt(fA.fy_n, fB.fy_n),
    fz_n: lerpOpt(fA.fz_n, fB.fz_n),
    mx_nm: lerpOpt(fA.mx_nm, fB.mx_nm),
    my_nm: lerpOpt(fA.my_nm, fB.my_nm),
    mz_nm: lerpOpt(fA.mz_nm, fB.mz_nm),
    courseYawRad: lerpOpt(fA.courseYawRad, fB.courseYawRad),
    shipXY: (fA.shipXY && fB.shipXY)
      ? [lerp(fA.shipXY[0], fB.shipXY[0]), lerp(fA.shipXY[1], fB.shipXY[1])]
      : (fA.shipXY ?? fB.shipXY ?? null),
  };
}

/**
 * Builds GPU texture data (RGBA32F, width = segCount, height = 4) for up to 4 trailing
 * 3D hydrofoil tip-vortex ribbons advected downstream from the recorded 6-DOF trace history.
 * Each texel stores (worldX, worldY, worldZ, strength).
 */
export function buildFoilRibbonTexData(trace, tSec, cfg, { interpolate = true } = {}) {
  if (!trace || !trace.frames || trace.frames.length === 0 || !cfg || !Array.isArray(cfg.tips) || cfg.tips.length === 0) {
    return null;
  }
  const ribbonCount = Math.min(4, cfg.tips.length);
  const segCount = Math.max(4, Math.min(32, Math.floor(cfg.maxSegments ?? 32)));
  const speedMps = Math.max(0.2, Number(cfg.speedMps ?? 3.0));
  const wakeLen = Math.max(0.4, Number(cfg.wakeLen ?? 3.8));
  const coreRadius = Math.max(0.006, Number(cfg.coreRadius ?? 0.032));
  const intensity = Math.max(0.0, Number(cfg.intensity ?? 1.15));
  const refForceN = Math.max(1.0, Number(cfg.refForceN ?? 2428.0));
  const t0 = trace.frames[0].t_s;

  const data = new Float32Array(segCount * 4 * 4);
  const boxMin = [Infinity, Infinity, Infinity];
  const boxMax = [-Infinity, -Infinity, -Infinity];

  // Sample trace poses once per downstream segment so all 4 ribbons share the same pose lookups
  const segSamples = new Array(segCount);
  const segDists = new Float32Array(segCount);
  for (let s = 0; s < segCount; s++) {
    const frac = s / (segCount - 1);
    const dist = frac * wakeLen;
    const age = dist / speedMps;
    segDists[s] = dist;
    segSamples[s] = sampleTraceAtTime(trace, Math.max(t0, tSec - age), { interpolate });
  }

  for (let r = 0; r < ribbonCount; r++) {
    const tip = cfg.tips[r];
    const tx = Number(tip[0]) || 0;
    const ty = Number(tip[1]) || 0;
    const tz = Number(tip[2]) || 0;
    const tipWeight = tip.length >= 4 ? Number(tip[3]) : 1.0;
    const ySign = ty >= 0 ? 1.0 : -1.0;

    for (let s = 0; s < segCount; s++) {
      const frac = s / (segCount - 1);
      const dist = segDists[s];
      const smp = segSamples[s];
      const piv = smp.pivot ?? [0, 0, 0];
      const rel = [tx - piv[0], ty - piv[1], tz - piv[2]];
      const rotRel = quatRotateVec(smp.quat, rel);

      // Advect aft along +x with mild inboard tip roll-up, lifting downwash, and subtle Crow wave
      const rollup = 0.042 * Math.min(dist, 1.6);
      const crowY = 0.015 * frac * frac * Math.sin(3.2 * dist - 5.5 * tSec + r * 1.65);
      const crowZ = 0.012 * frac * frac * Math.cos(2.8 * dist - 5.0 * tSec + r * 2.1);
      const downwash = 0.030 * Math.min(dist, 2.4);

      const wx = smp.cg[0] + rotRel[0] + dist;
      const wy = smp.cg[1] + rotRel[1] - ySign * rollup + crowY;
      const wz = Math.min(-0.04, smp.cg[2] + rotRel[2] - downwash + crowZ);

      const fz = smp.fz_n != null ? smp.fz_n : refForceN;
      const liftMod = Math.max(0.55, Math.min(1.45, 0.65 + 0.35 * (fz / refForceN)));
      const strength = tipWeight * liftMod;

      const idx = (r * segCount + s) * 4;
      data[idx] = wx;
      data[idx + 1] = wy;
      data[idx + 2] = wz;
      data[idx + 3] = strength;

      if (wx < boxMin[0]) boxMin[0] = wx;
      if (wy < boxMin[1]) boxMin[1] = wy;
      if (wz < boxMin[2]) boxMin[2] = wz;
      if (wx > boxMax[0]) boxMax[0] = wx;
      if (wy > boxMax[1]) boxMax[1] = wy;
      if (wz > boxMax[2]) boxMax[2] = wz;
    }
  }

  const pad = Math.max(0.18, 4.5 * coreRadius);
  return {
    data,
    width: segCount,
    height: 4,
    ribbonCount,
    segCount,
    coreRadius,
    intensity,
    boxMin: [boxMin[0] - pad, boxMin[1] - pad, boxMin[2] - pad],
    boxMax: [boxMax[0] + pad, boxMax[1] + pad, boxMax[2] + pad],
  };
}

// ============================================================================
// Built-In Coupled 6DOF Seakeeping + Free-Surface Trace Generator
// ============================================================================

/**
 * Generates a realistic, hull-scaled time-stepped 6DOF simulation trace with dynamic 2D free-surface
 * elevation grids `eta(x, y, t)` for any loaded Format-v2 SDFBrick:
 *   - 'oblique-waves'      : Quartering 2nd-order Stokes wave train + Kelvin wake + full 6DOF motion
 *   - 'head-seas-irregular': Multi-component directional JONSWAP sea + Kelvin wake + 6DOF response
 *   - 'roll-decay'         : Free roll decay from 18 deg heel + radiated port/starboard waves
 */
export function generateDemo6DofTrace(brick, scenario = 'oblique-waves', opts = {}) {
  const m = brick.meta;
  const demihullOffset = opts.demihullOffset ?? (m.reference?.demihullOffset ?? 0.0);
  const { localMin, localMax } = computeLocalBrickBounds(m, demihullOffset);

  const L = Math.max(localMax[0] - localMin[0], 1.0);
  const B = Math.max(localMax[1] - localMin[1], 0.25);
  const cx0 = 0.5 * (localMin[0] + localMax[0]);
  const cy0 = 0.5 * (localMin[1] + localMax[1]);
  const pivot = [cx0, cy0, 0.0];

  const nFrames = opts.nFrames ?? 84;
  const duration = opts.duration ?? 7.0;
  const nx = opts.nx ?? 152;
  const ny = opts.ny ?? 92;

  // Wave domain covers [-1.8 L .. +2.6 L] around hull center so bow waves & Kelvin wake shine
  const xMin = cx0 - 1.85 * L;
  const xMax = cx0 + 2.65 * L;
  const yHalf = 1.65 * L;
  const dx = (xMax - xMin) / (nx - 1);
  const dy = (2.0 * yHalf) / (ny - 1);
  const origin = [xMin, cy0 - yHalf];

  // Forward speed U corresponding to Froude number Fn ~ 0.30 (0 for roll decay)
  const U = scenario === 'roll-decay' ? 0.0 : 0.30 * Math.sqrt(G * L);
  const kKelvin = U > 1e-3 ? G / (U * U) : 1.0;

  // Wave spectral components: { A, kx, ky, omegaE, phase }
  // Hull bow faces -x (frame.forward = "-x"), so head waves propagate in +x direction (kx > 0).
  const comps = [];
  if (scenario === 'head-seas-irregular') {
    // 10-component JONSWAP-like directional spectrum
    const lambdas = [0.75, 0.92, 1.08, 1.22, 1.38, 1.56, 1.78, 2.05, 1.15, 1.48];
    const weights = [0.22, 0.45, 0.80, 1.00, 0.92, 0.68, 0.46, 0.30, 0.35, 0.32];
    const anglesDeg = [-18, -8, 4, 14, -12, 22, -6, 10, 32, -28];
    const phases = [0.3, 1.7, 2.9, 4.1, 0.9, 5.2, 3.6, 2.1, 4.8, 1.2];
    const baseAmp = 0.017 * L;
    for (let j = 0; j < lambdas.length; j++) {
      const lam = lambdas[j] * L;
      const k = (2.0 * Math.PI) / lam;
      const beta = anglesDeg[j] * DEG2RAD;
      const kx = k * Math.cos(beta);
      const ky = k * Math.sin(beta);
      const omega = Math.sqrt(G * k);
      const omegaE = omega + kx * U;
      comps.push({ A: baseAmp * weights[j] * 0.48, k, kx, ky, omegaE, phase: phases[j] });
    }
  } else if (scenario === 'oblique-waves') {
    // Primary bow-quartering wave (28 deg off bow) + subtle cross swell for genuine 6DOF coupling
    const lam1 = 1.30 * L;
    const k1 = (2.0 * Math.PI) / lam1;
    const beta1 = 28.0 * DEG2RAD;
    const kx1 = k1 * Math.cos(beta1);
    const ky1 = k1 * Math.sin(beta1);
    const w1 = Math.sqrt(G * k1);
    comps.push({ A: 0.025 * L, k: k1, kx: kx1, ky: ky1, omegaE: w1 + kx1 * U, phase: 0.0, stokes2: true });

    const lam2 = 0.88 * L;
    const k2 = (2.0 * Math.PI) / lam2;
    const beta2 = -42.0 * DEG2RAD;
    const kx2 = k2 * Math.cos(beta2);
    const ky2 = k2 * Math.sin(beta2);
    const w2 = Math.sqrt(G * k2);
    comps.push({ A: 0.0085 * L, k: k2, kx: kx2, ky: ky2, omegaE: w2 + kx2 * U, phase: 1.4, stokes2: false });
  }

  // Precompute Kelvin wake spatial pattern in hull-fixed coordinates (bow at localMin[0], stern at localMax[0])
  const kelvinGrid = new Float32Array(nx * ny);
  if (U > 0.05) {
    const xBow = localMin[0] + 0.05 * L;
    const xStern = localMax[0] - 0.05 * L;
    const wakeAmp = 0.014 * L;
    for (let ix = 0; ix < nx; ix++) {
      const x = origin[0] + ix * dx;
      for (let iy = 0; iy < ny; iy++) {
        const y = origin[1] + iy * dy;
        const dyHull = y - cy0;
        const ay = Math.abs(dyHull);
        let wk = 0.0;

        // Bow Kelvin wave system (x > xBow)
        const dxB = x - xBow;
        if (dxB > -0.15 * L) {
          // Local bow wave crest pile-up right at stem
          const bowPile = Math.exp(-((dxB * dxB) / (0.045 * L * L) + (ay * ay) / (0.035 * L * L)));
          wk += 0.95 * wakeAmp * bowPile;
          if (dxB > 0.02 * L) {
            const r = Math.hypot(dxB, ay);
            const tanA = ay / Math.max(dxB, 1e-4);
            // Kelvin wedge half-angle tan(19.47 deg) = 0.3536
            const wedge = Math.exp(-Math.pow(Math.max(0.0, tanA - 0.33) / 0.14, 2.0));
            const decay = 1.0 / Math.sqrt(1.0 + 1.4 * r / L);
            // Transverse + divergent crests inside Kelvin wedge
            const phaseTrans = kKelvin * dxB * (1.0 + 0.35 * tanA * tanA);
            const phaseDiv = kKelvin * (dxB * 0.42 + ay * 1.65);
            const cuspBoost = 1.0 + 0.65 * Math.exp(-Math.pow((tanA - 0.32) / 0.09, 2.0));
            wk += wakeAmp * decay * wedge * (
              0.52 * Math.cos(phaseTrans - 0.4) +
              0.45 * cuspBoost * Math.cos(phaseDiv - 0.7) * Math.min(1.0, ay / (0.14 * L))
            );
          }
        }
        // Stern trough + wake interference
        const dxS = x - xStern;
        if (dxS > 0.02 * L) {
          const rS = Math.hypot(dxS, ay);
          const tanS = ay / Math.max(dxS, 1e-4);
          const wedgeS = Math.exp(-Math.pow(Math.max(0.0, tanS - 0.33) / 0.15, 2.0));
          const decayS = 1.0 / Math.sqrt(1.0 + 1.8 * rS / L);
          wk -= 0.55 * wakeAmp * decayS * wedgeS * Math.cos(kKelvin * dxS * (1.0 + 0.30 * tanS * tanS) + 0.3);
        }
        kelvinGrid[ix * ny + iy] = wk;
      }
    }
  }

  const frames = [];
  let globalMaxAbsEta = 0.0;
  const rollOmega = Math.sqrt(G / Math.max(0.22 * B, 0.08)); // Natural roll frequency

  for (let fi = 0; fi < nFrames; fi++) {
    const t = (fi / Math.max(1, nFrames - 1)) * duration;
    let surge = 0, sway = 0, heave = 0, roll = 0, pitch = 0, yaw = 0;

    if (scenario === 'roll-decay') {
      // Damped free roll decay from 18 deg initial heel + slight heave/sway coupling
      const zeta = 0.055;
      const env = Math.exp(-zeta * rollOmega * t);
      roll = 18.0 * DEG2RAD * env * Math.cos(rollOmega * t);
      sway = -0.045 * B * env * Math.sin(rollOmega * t);
      heave = -0.012 * B * env * env * (1.0 - Math.cos(2.0 * rollOmega * t));
      pitch = 0.6 * DEG2RAD * env * Math.sin(0.5 * rollOmega * t);
      yaw = 0.8 * DEG2RAD * env * Math.sin(rollOmega * t + 0.4);
    } else {
      // Linear + phase-lagged RAO superposition over wave components
      for (const c of comps) {
        const th = c.kx * cx0 + c.ky * cy0 - c.omegaE * t + c.phase;
        const etaC = c.A * Math.cos(th);
        const slopeX = -c.A * c.kx * Math.sin(th);
        const slopeY = -c.A * c.ky * Math.sin(th);
        // Realistic hydrodynamic RAO amplitudes & phase lags
        heave += 0.92 * c.A * Math.cos(th - 0.22);
        pitch += 1.05 * c.A * c.kx * Math.sin(th - 0.30);
        roll  += -2.35 * c.A * c.ky * Math.sin(th - 0.45);
        surge += -0.55 * c.A * (c.kx / c.k) * Math.sin(th - 0.15);
        sway  += -0.65 * c.A * (c.ky / c.k) * Math.sin(th - 0.25);
        yaw   += 0.85 * c.A * (c.kx * c.ky / c.k) * Math.cos(th - 0.35);
        void etaC; void slopeX; void slopeY;
      }
      // Steady running trim & sinkage at Fn ~ 0.30
      heave -= 0.008 * L;
      pitch -= 0.85 * DEG2RAD;
    }

    const cg = [pivot[0] + surge, pivot[1] + sway, pivot[2] + heave];
    const quat = eulerZyxToQuat(roll, pitch, yaw);
    const rpyDeg = quatToEulerZyxDeg(quat);

    // Evaluate free-surface eta(x, y, t) on (nx, ny) grid
    const eta = new Float32Array(nx * ny);
    let fMax = 0.0;

    if (scenario === 'roll-decay') {
      const kRad = (rollOmega * rollOmega) / G;
      const cGroup = 0.5 * (G / rollOmega);
      const radAmp = 0.030 * B;
      for (let ix = 0; ix < nx; ix++) {
        const x = origin[0] + ix * dx;
        const xEnv = Math.exp(-Math.pow((x - cx0) / (0.62 * L), 4.0));
        for (let iy = 0; iy < ny; iy++) {
          const y = origin[1] + iy * dy;
          const dyH = y - cy0;
          const distY = Math.max(0.0, Math.abs(dyH) - 0.42 * B);
          const signY = dyH >= 0 ? 1.0 : -1.0;
          // Outward-propagating antisymmetric radiation wave packet from rolling hull
          const tRet = t - distY / Math.max(cGroup, 0.2);
          let h = 0.0;
          if (tRet > 0.0) {
            const front = Math.min(1.0, tRet * 3.0);
            const envR = Math.exp(-0.055 * rollOmega * tRet) / Math.sqrt(1.0 + distY / (0.4 * B));
            h = signY * radAmp * xEnv * front * envR * Math.sin(kRad * distY - rollOmega * t);
          }
          eta[ix * ny + iy] = h;
          const a = Math.abs(h);
          if (a > fMax) fMax = a;
        }
      }
    } else {
      for (let ix = 0; ix < nx; ix++) {
        const x = origin[0] + ix * dx;
        const row = ix * ny;
        for (let iy = 0; iy < ny; iy++) {
          const y = origin[1] + iy * dy;
          let h = kelvinGrid[row + iy];
          for (let j = 0; j < comps.length; j++) {
            const c = comps[j];
            const th = c.kx * x + c.ky * y - c.omegaE * t + c.phase;
            h += c.A * Math.cos(th);
            if (c.stokes2) {
              // 2nd-order Stokes sharper crests & flatter troughs
              h += 0.5 * c.A * c.A * c.k * Math.cos(2.0 * th);
            }
          }
          eta[row + iy] = h;
          const a = Math.abs(h);
          if (a > fMax) fMax = a;
        }
      }
    }

    if (fMax > globalMaxAbsEta) globalMaxAbsEta = fMax;

    // Approximate hydrostatic + hydrodynamic telemetry forces/moments for the linked plot
    const dispMass = 1025.0 * 0.45 * L * B * Math.max(0.06 * L, Math.abs(localMin[2]));
    const fx_n = -0.018 * dispMass * G * (U > 0 ? 1.0 + 0.35 * Math.sin(2.5 * t) : 0.0);
    const fz_n = -dispMass * G * (heave / Math.max(0.15 * L, 0.1));
    const my_nm = -dispMass * G * 0.35 * L * pitch;
    const mx_nm = -dispMass * G * 0.18 * B * roll;

    frames.push({
      step: fi * 10,
      t_s: t,
      z_ref: 0.0,
      cg,
      pivot,
      quat,
      rpyDeg,
      demihullOffset,
      fx_n,
      fy_n: -0.25 * dispMass * G * (sway / Math.max(B, 0.2)),
      fz_n,
      mx_nm,
      my_nm,
      mz_nm: -0.10 * dispMass * G * L * yaw,
      max_co: 0.32,
      wave_json: null,
      wave: {
        name: `${scenario}_f${fi}`,
        nx,
        ny,
        origin,
        spacing: [dx, dy],
        symY: false,
        maxAbsEta: fMax,
        eta,
        key: `${brick.name}:${scenario}:${fi}`,
      },
    });
  }

  const labelMap = {
    'oblique-waves': '6DOF Oblique Stokes Waves + Kelvin Wake',
    'head-seas-irregular': '6DOF Directional Irregular Sea (JONSWAP)',
    'roll-decay': '6DOF Free Roll Decay + Radiated Waves',
  };

  return {
    name: `${brick.name} — ${labelMap[scenario] ?? scenario}`,
    brickUrl: null,
    pivot,
    demihullOffset,
    globalMaxAbsEta,
    frames,
  };
}
