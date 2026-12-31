// Node.js verification tests for Format-v2 SDFBrick math, 2D texture atlas packing,
// SE(3) quaternion / rotation conventions, and time-stepped 6DOF free-surface trace interpolation.

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  computeLocalBrickBounds,
  computeWorldBrickBounds,
  createDemoHullBrick,
  normalizeBrickMeta,
  packLinearToAtlas2D,
  quatRotateVec,
  quatToRotMatricesGL,
  sampleBrickPhi,
  validateBrick,
} from '../src/sdf_brick.js';
import {
  eulerZyxToQuat,
  generateDemo6DofTrace,
  quatSlerp,
  quatToEulerZyxDeg,
  sampleTraceAtTime,
  sampleWaveEtaCpu,
} from '../src/trace_6dof.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '../../..');

function readBrickDisk(basePath) {
  const meta = normalizeBrickMeta(JSON.parse(fs.readFileSync(`${basePath}.json`, 'utf8')));
  const readBuf = (p) => {
    const b = fs.readFileSync(p);
    return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
  };
  const slots = new Int32Array(readBuf(`${basePath}.blocks.bin`));
  const pool = new Float32Array(readBuf(`${basePath}.pool.bin`));
  const coarse = new Float32Array(readBuf(`${basePath}.coarse.bin`));
  return validateBrick({ name: path.basename(basePath), meta, slots, pool, coarse });
}

// 1. Real validation/bricks Format-v2 loading & SDF sampling parity
const wigleyPath = path.join(repoRoot, 'validation/bricks/wigley_kajitani');
if (fs.existsSync(`${wigleyPath}.json`)) {
  const wigley = readBrickDisk(wigleyPath);
  // Interior of Wigley hull (midship, submerged) must be negative
  const phiInside = sampleBrickPhi(wigley, [0.0, 0.0, -0.06]);
  assert.ok(phiInside < -0.03, `Expected interior phi < -0.03, got ${phiInside}`);
  // Midship waterline half-beam is B/2 = 0.125 m -> |phi| near 0
  const phiWl = sampleBrickPhi(wigley, [0.0, 0.125, 0.0]);
  assert.ok(Math.abs(phiWl) < 0.008, `Expected waterline phi ~ 0, got ${phiWl}`);
  // Symmetry fold across y = 0 must be exact
  const phiPort = sampleBrickPhi(wigley, [0.25, -0.11, -0.04]);
  const phiStbd = sampleBrickPhi(wigley, [0.25, 0.11, -0.04]);
  assert.ok(Math.abs(phiPort - phiStbd) < 1e-12, `Symmetry mismatch: ${phiPort} vs ${phiStbd}`);
  // Exterior far point must be positive and grow with distance
  const phiFar1 = sampleBrickPhi(wigley, [0.0, 0.8, 0.0]);
  const phiFar2 = sampleBrickPhi(wigley, [0.0, 1.8, 0.0]);
  assert.ok(phiFar1 > 0.5 && phiFar2 > phiFar1 + 0.9, `Exterior AABB extension mismatch: ${phiFar1}, ${phiFar2}`);
  console.log(`PASS real wigley_kajitani brick: phiInside=${phiInside.toFixed(4)}, phiWl=${phiWl.toFixed(5)}`);
}

const dtmbPath = path.join(repoRoot, 'validation/bricks/dtmb5415');
if (fs.existsSync(`${dtmbPath}.json`)) {
  const dtmb = readBrickDisk(dtmbPath);
  const pack = packLinearToAtlas2D(dtmb.pool, 4096);
  assert.ok(pack.width <= 4096 && pack.height <= 4096, `DTMB5415 pool pack dims ${pack.width}x${pack.height}`);
  // Verify exact bitshift addressing for sampled indices
  for (const idx of [0, 1, 999, 4095, 4096, 123456, dtmb.pool.length - 1]) {
    const tx = idx & pack.mask;
    const ty = idx >> pack.shift;
    const got = pack.data[ty * pack.width + tx];
    assert.equal(got, dtmb.pool[idx], `Atlas mismatch at idx=${idx}`);
  }
  console.log(`PASS real dtmb5415 brick & 2D atlas packing (${dtmb.pool.length} floats -> ${pack.width}x${pack.height})`);
}

// 2. Procedural Format-v2 demo bricks
for (const preset of ['wigley', 'planing', 'catamaran']) {
  const b = createDemoHullBrick(preset);
  assert.ok(b.meta.activeBlocks > 10, `Demo ${preset} should have active fine blocks`);
  const phiCtr = sampleBrickPhi(b, [0.0, 0.0, -0.05], 0.0);
  assert.ok(phiCtr < 0.0, `Demo ${preset} center should be inside hull (got ${phiCtr})`);
  const phiOut = sampleBrickPhi(b, [0.0, 1.5, 0.5], 0.0);
  assert.ok(phiOut > 0.5, `Demo ${preset} exterior should be positive (got ${phiOut})`);
}
console.log('PASS procedural demo Format-v2 bricks (wigley, planing, catamaran)');

// 3. Quaternion, Euler ZYX, SLERP, and GL mat3 R / R^T orthogonality
const rollDeg = 12.5, pitchDeg = -4.25, yawDeg = 18.0;
const q = eulerZyxToQuat(
  rollDeg * Math.PI / 180,
  pitchDeg * Math.PI / 180,
  yawDeg * Math.PI / 180,
);
const [rOut, pOut, yOut] = quatToEulerZyxDeg(q);
assert.ok(Math.abs(rOut - rollDeg) < 1e-9);
assert.ok(Math.abs(pOut - pitchDeg) < 1e-9);
assert.ok(Math.abs(yOut - yawDeg) < 1e-9);

const { rotT, rot } = quatToRotMatricesGL(q);
const v = [1.3, -0.7, 0.4];
const vQuat = quatRotateVec(q, v);
// Column-major mat3 multiply: (M * v)[r] = sum_c M[c*3 + r] * v[c]
const mulMat3 = (m, vec) => [
  m[0] * vec[0] + m[3] * vec[1] + m[6] * vec[2],
  m[1] * vec[0] + m[4] * vec[1] + m[7] * vec[2],
  m[2] * vec[0] + m[5] * vec[1] + m[8] * vec[2],
];
const vRot = mulMat3(rot, v);
const vRoundTrip = mulMat3(rotT, vRot);
for (let k = 0; k < 3; k++) {
  assert.ok(Math.abs(vRot[k] - vQuat[k]) < 1e-6, `R*v != quatRotateVec at axis ${k}`);
  assert.ok(Math.abs(vRoundTrip[k] - v[k]) < 1e-6, `R^T*R*v != v at axis ${k}`);
}
// Antipodal SLERP shortest path
const qNeg = q.map(x => -x);
const qMid = quatSlerp(q, qNeg, 0.5);
const dotMid = Math.abs(q[0] * qMid[0] + q[1] * qMid[1] + q[2] * qMid[2] + q[3] * qMid[3]);
assert.ok(dotMid > 0.999999, `Antipodal SLERP failed: dot=${dotMid}`);
console.log('PASS SE(3) quaternion, Euler ZYX, SLERP, and GLSL mat3 R/R^T parity');

// 4. 6DOF Trace generation, SLERP/wave interpolation, & wave domain edge taper
const demoBrick = createDemoHullBrick('wigley');
const trace = generateDemo6DofTrace(demoBrick, 'oblique-waves', { nFrames: 24, duration: 2.3 });
assert.equal(trace.frames.length, 24);
assert.ok(trace.globalMaxAbsEta > 0.01);

const sMid = sampleTraceAtTime(trace, 0.55, { interpolate: true });
assert.ok(sMid.waveA && sMid.waveB && sMid.waveBlend > 0.0 && sMid.waveBlend < 1.0);
// Wave heightfield outer boundary must taper smoothly to 0
const w = sMid.waveA;
const etaEdge = sampleWaveEtaCpu(w, w.origin[0], w.origin[1]);
const etaOutside = sampleWaveEtaCpu(w, w.origin[0] - 5.0, w.origin[1]);
assert.equal(Math.abs(etaEdge), 0, 'Wave edge must taper cleanly to 0');
assert.equal(Math.abs(etaOutside), 0, 'Outside wave domain must return 0');

// Rotated AABB contains rotated corners
const { localMin, localMax } = computeLocalBrickBounds(demoBrick.meta, 0.0);
const { bmin, bmax } = computeWorldBrickBounds(localMin, localMax, sMid.cg, sMid.pivot, sMid.quat);
assert.ok(bmax[0] > bmin[0] && bmax[1] > bmin[1] && bmax[2] > bmin[2]);
console.log('PASS 6DOF trace generation, SLERP/wave interpolation, & wave edge taper');

// 5. Catamaran demihullOffset > 0 folding & symmetry
const catBrick = createDemoHullBrick('catamaran');
const demiOff = 0.55;
const phiPortHull = sampleBrickPhi(catBrick, [0.0, -demiOff, -0.04], demiOff);
const phiStbdHull = sampleBrickPhi(catBrick, [0.0, +demiOff, -0.04], demiOff);
const phiTunnel = sampleBrickPhi(catBrick, [0.0, 0.0, -0.04], demiOff);
assert.ok(phiPortHull < -0.02, `Expected port demihull interior < -0.02, got ${phiPortHull}`);
assert.ok(Math.abs(phiPortHull - phiStbdHull) < 1e-12, `Catamaran demihull symmetry mismatch: ${phiPortHull} vs ${phiStbdHull}`);
assert.ok(phiTunnel > 0.25, `Expected catamaran tunnel centerline exterior > 0.25, got ${phiTunnel}`);
console.log(`PASS catamaran demihullOffset=${demiOff} fold (hull=${phiPortHull.toFixed(4)}, tunnel=${phiTunnel.toFixed(4)})`);

// 6. Half-domain symY = true wave symmetry across y = originY
{
  const nx = 17, ny = 9;
  const eta = new Float32Array(nx * ny);
  for (let ix = 0; ix < nx; ix++) {
    for (let iy = 0; iy < ny; iy++) {
      eta[ix * ny + iy] = 0.08 * Math.cos(0.4 * ix) * Math.exp(-0.15 * iy);
    }
  }
  const symWave = { nx, ny, origin: [-2.0, 0.0], spacing: [0.25, 0.25], symY: true, eta };
  const ePos = sampleWaveEtaCpu(symWave, 0.1, +0.35);
  const eNeg = sampleWaveEtaCpu(symWave, 0.1, -0.35);
  const eCtr = sampleWaveEtaCpu(symWave, 0.1, 0.0);
  assert.ok(Math.abs(ePos - eNeg) < 1e-12, `symY wave mirror mismatch: ${ePos} vs ${eNeg}`);
  assert.ok(Math.abs(eCtr) > 0.001, `symY centerline eta unexpectedly zero: ${eCtr}`);
}
console.log('PASS symY=true wave symmetry across y = originY');

// 7. packLinearToAtlas2D non-POT maxTexSize boundary guard
for (const [len, maxTex] of [[5000, 3000], [10000, 3000], [500, 100], [64, 64]]) {
  const arr = new Float32Array(len);
  for (let i = 0; i < len; i++) arr[i] = i * 0.25;
  const p = packLinearToAtlas2D(arr, maxTex);
  assert.ok(p.width <= maxTex, `pack width ${p.width} exceeded non-POT maxTex=${maxTex}`);
  assert.equal((p.width & (p.width - 1)), 0, `pack width ${p.width} must be power of two`);
  assert.ok(p.width * p.height >= len, `pack ${p.width}x${p.height} too small for ${len}`);
  for (const idx of [0, 1, Math.floor(len / 2), len - 1]) {
    const tx = idx & p.mask;
    const ty = idx >> p.shift;
    assert.equal(p.data[ty * p.width + tx], arr[idx], `non-POT atlas lookup mismatch at ${idx}`);
  }
}
console.log('PASS packLinearToAtlas2D non-POT maxTexSize boundary checks');

// 8. pack_trace.py: preserves pivot & demihull_offset, rejects mixed missing wave_json
{
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'lamx_pack_trace_test_'));
  try {
    const packScript = path.join(repoRoot, 'web/sdf-raymarch/tools/pack_trace.py');
    const makeWave = (stem, val) => {
      const binName = `${stem}.wave.bin`;
      const f32 = new Float32Array(4 * 3).fill(val);
      fs.writeFileSync(path.join(tmpDir, binName), Buffer.from(f32.buffer));
      fs.writeFileSync(path.join(tmpDir, `${stem}.wave.json`), JSON.stringify({
        nx: 4, ny: 3, origin: [-1.0, 0.0], spacing: [0.5, 0.5], sym_y: true,
        min_eta: val, max_eta: val, max_abs_eta: Math.abs(val), eta_file: binName,
      }));
    };
    makeWave('step_00001', 0.05);
    makeWave('step_00002', -0.04);

    fs.writeFileSync(path.join(tmpDir, 'sequence.json'), JSON.stringify({
      version: 1,
      frames: [
        {
          step: 1, t_s: 0.0, cg: [0.1, 0.0, 0.02], pivot: [0.05, 0.0, -0.03],
          quat: [1, 0, 0, 0], demihull_offset: 0.45, wave_json: 'step_00001.wave.json',
        },
        {
          step: 2, t_s: 0.1, cg: [0.2, 0.0, -0.01], pivot: [0.05, 0.0, -0.03],
          quat: [1, 0, 0, 0], demihull_offset: 0.45, wave_json: 'step_00002.wave.json',
        },
      ],
    }));
    const outPrefix = path.join(tmpDir, 'packed');
    execFileSync('python3', [packScript, tmpDir, '-o', outPrefix], { stdio: 'pipe' });
    const packed = JSON.parse(fs.readFileSync(`${outPrefix}.6dof.json`, 'utf8'));
    assert.deepEqual(packed.frames[0].pivot, [0.05, 0.0, -0.03]);
    assert.equal(packed.frames[0].demihull_offset, 0.45);
    assert.deepEqual(packed.pivot, [0.05, 0.0, -0.03]);
    assert.equal(packed.demihullOffset, 0.45);
    assert.equal(packed.waveGrid.nx, 4);
    assert.equal(packed.waveGrid.ny, 3);
    assert.equal(packed.waveGrid.symY, true);
    assert.equal(fs.statSync(`${outPrefix}.waves.bin`).size, 2 * 4 * 3 * 4);

    // Mixed present/missing wave_json must fail loudly rather than silently shifting frames
    fs.writeFileSync(path.join(tmpDir, 'sequence.json'), JSON.stringify({
      version: 1,
      frames: [
        { step: 1, t_s: 0.0, cg: [0, 0, 0], wave_json: 'step_00001.wave.json' },
        { step: 2, t_s: 0.1, cg: [0, 0, 0] },
      ],
    }));
    let threw = false;
    try {
      execFileSync('python3', [packScript, tmpDir, '-o', path.join(tmpDir, 'bad')], { stdio: 'pipe' });
    } catch {
      threw = true;
    }
    assert.ok(threw, 'pack_trace.py must reject mixed missing/present wave_json frames');
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}
console.log('PASS pack_trace.py 6DOF pivot/demihull_offset preservation & mixed wave_json rejection');
console.log('ALL TESTS PASSED');
