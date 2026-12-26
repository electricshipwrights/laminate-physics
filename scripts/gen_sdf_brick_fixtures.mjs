#!/usr/bin/env node
/**
 * Generates golden SDF-brick & multi-brick CSG verification fixtures (`lam_sdf_brick/problems.json`)
 * directly from a sibling `../network-surface` checkout's watertight variational B-spline solid SDF & C1 quadratic brick baker.
 *
 * Prerequisites:
 *   - Sibling checkout at `../network-surface` built via `npm run build` (`dist/index.js`).
 *   - Run from repo root: `node --import ../network-surface/scripts/ts-loader.mjs scripts/gen_sdf_brick_fixtures.mjs`
 *
 * Tests:
 *   1. `brick_sample_f64`: Monohull + 6-DOF + catamaran (`demihullOffset > 0`) + exterior extension.
 *   2. `brick_chi_f32`: `F32` brick sampling & C1 smoothstep cut-cell solid fraction `chi`.
 *   3. `brick_cutcell_volume_f64`: Exhaustive G4 `@grad` check across ALL brick coeffs, pts, geom, pose, epsSdf.
 *   4. `craft_csg_phi_f64`: 4-slot packed multi-brick CSG atlas (catamaran demihull + C2 smooth-union bridgedeck
 *      wetdeck tunnel + C2 smooth-subtract cockpit recess + inactive slot), verifying exact `phi`, blended `grad`,
 *      and AABB early-out parity.
 *   5. `craft_csg_chi_f32`: `F32` multi-brick CSG cut-cell `chi` with Component-0..3 AABB early-out.
 *   6. `csg_smooth_union_volume_f64`: Exhaustive G4 `@grad` check through two-brick C2 smooth-union CSG
 *      (demihull + bridgedeck) verifying ALL coeffs of BOTH bricks + poses + geoms + fillet radius `smoothK` + `epsSdf`.
 */
import fs from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const ROOT = path.resolve(__dirname, "..")
const NS_ROOT = path.resolve(ROOT, "..", "network-surface")

const ns = await import(path.join(NS_ROOT, "dist", "index.js"))
const { HULL_ZOO } = await import(path.join(NS_ROOT, "zoo.ts"))

const pair = (a, b) => ({ pair: [a, b] })
const tuple = (...xs) => xs.reduceRight((acc, x) => pair(x, acc))
const jint = (n) => ({ int: Math.trunc(n) })
const jbool = (b) => Boolean(b)
const vec3 = (v) => tuple(v[0], v[1], v[2])
const complex = (re, im) => pair(re, im)
const quat2x2 = (q) => pair(complex(q[0], q[1]), complex(q[2], q[3]))

function qMul(a, b) {
  return [
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
    a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
  ]
}

// Matches `buildPoseMatrix` in `network-surface/src/sdf.ts`: R = R_yaw * R_pitch * R_roll.
function eulerToQuat(roll, pitch, yaw) {
  const qr = [Math.cos(0.5 * roll), Math.sin(0.5 * roll), 0, 0]
  const qp = [Math.cos(0.5 * pitch), 0, Math.sin(0.5 * pitch), 0]
  const qy = [Math.cos(0.5 * yaw), 0, 0, Math.sin(0.5 * yaw)]
  return qMul(qMul(qy, qp), qr)
}

function encodeGeom(brick) {
  const symVal = brick.symmetry ? brick.symmetry.value : 0.0
  return tuple(vec3(brick.origin), vec3(brick.spacing), symVal)
}

function encodePose(pose) {
  const cg = pose.cg ?? [0, 0, 0]
  const pivot = pose.pivot ?? [0, 0, 0]
  const q = eulerToQuat(pose.roll ?? 0, pose.pitch ?? 0, pose.yaw ?? 0)
  const demi = pose.demihullOffset ?? 0
  return tuple(vec3(cg), vec3(pivot), quat2x2(q), demi)
}

function encodeSample(s) {
  return pair(s.phi, vec3(s.grad))
}

function encodeCraftComp({
  atlasOffset,
  brick,
  csgOp,
  localOffset = [0, 0, 0],
  demiOff = 0.0,
  smoothK = 0.0,
  active = true,
}) {
  const symAxis = brick.symmetry ? brick.symmetry.axis : -1
  return tuple(
    jint(atlasOffset),
    jint(brick.nx),
    jint(brick.ny),
    jint(brick.nz),
    jint(symAxis),
    jint(csgOp),
    encodeGeom(brick),
    vec3(localOffset),
    demiOff,
    smoothK,
    jbool(active),
  )
}

// Exact C2 cubic smooth-min / smooth-max CSG oracles matching `stdlib/sdf_brick.lam`
function csgSmoothUnionSample(sa, sb, k) {
  const a = sa.phi
  const b = sb.phi
  const h = k > 1e-12 ? Math.max(k - Math.abs(a - b), 0) / k : 0
  const phi = Math.min(a, b) - (k / 6) * h * h * h
  const wb = a <= b ? 0.5 * h * h : 1 - 0.5 * h * h
  const wa = 1 - wb
  return {
    phi,
    grad: [
      wa * sa.grad[0] + wb * sb.grad[0],
      wa * sa.grad[1] + wb * sb.grad[1],
      wa * sa.grad[2] + wb * sb.grad[2],
    ],
  }
}

function csgSmoothIntersectSample(sa, sb, k) {
  const a = sa.phi
  const b = sb.phi
  const h = k > 1e-12 ? Math.max(k - Math.abs(a - b), 0) / k : 0
  const phi = Math.max(a, b) + (k / 6) * h * h * h
  const wb = a >= b ? 0.5 * h * h : 1 - 0.5 * h * h
  const wa = 1 - wb
  return {
    phi,
    grad: [
      wa * sa.grad[0] + wb * sb.grad[0],
      wa * sa.grad[1] + wb * sb.grad[1],
      wa * sa.grad[2] + wb * sb.grad[2],
    ],
  }
}

function csgSmoothSubtractSample(sBase, sCut, k) {
  return csgSmoothIntersectSample(sBase, { phi: -sCut.phi, grad: [-sCut.grad[0], -sCut.grad[1], -sCut.grad[2]] }, k)
}

function buildWarpedPlaningSurface() {
  const fam = HULL_ZOO.find((f) => f.id === "warped-planing")
  if (!fam) throw new Error("warped-planing hull not found in HULL_ZOO")
  const theta0 = fam.params.map((p) => p.defaultValue)
  const spec = fam.buildSpec(theta0)
  const model = ns.setupParametricVariationalSurface(spec)
  const res = model.evaluate(model.baselineTargets)
  return res.surface
}

// Builds a variational B-spline bridgedeck / arched wetdeck tunnel half-solid (y >= 0) using `network-surface`!
// Spans x in [-1.4, 2.2], y in [0, 0.98] (overlapping into inboard demihull at y_demi=0.85),
// with arched wetdeck tunnel underside z_bot(y) = 0.04 + 0.08 * (1 - (y/0.98)^2) and flat upper deck z_top = 0.24.
function buildBridgedeckSurface() {
  const uVals = [0, 0.25, 0.5, 0.75, 1.0]
  const vVals = [0, 0.25, 0.5, 0.75, 1.0]
  const x0 = -1.4
  const x1 = 2.2
  const yMax = 0.98
  const zTop = 0.24
  const groups = uVals.map((u, idx) => {
    const x = x0 + (x1 - x0) * u
    const samples = []
    const targets = []
    for (const v of vVals) {
      // v in [0, 0.5]: arched wetdeck underside from centerline (y=0) to outboard (y=yMax)
      // v in [0.5, 1.0]: vertical outboard side up to deck edge (y=yMax, z=zTop); deck cap closes v=1 to y=0!
      let y, z
      if (v <= 0.5) {
        const t = v / 0.5
        y = yMax * t
        z = 0.04 + 0.08 * (1 - t * t)
      } else {
        const t = (v - 0.5) / 0.5
        y = yMax
        z = 0.04 + (zTop - 0.04) * t
      }
      samples.push({ u, v, weight: 5e6 })
      targets.push([x, y, z])
    }
    return { kind: "section", name: `bd_${idx}`, samples, targets }
  })
  const spec = {
    uSpans: 4,
    vSpansPerPanel: [2, 2],
    chines: [{ v: 0.5, mode: "hard" }],
    symmetry: { edge: "v0", axis: 1, value: 0 },
    groups,
  }
  const model = ns.setupParametricVariationalSurface(spec)
  return model.evaluate(model.baselineTargets).surface
}

// Builds a compact box-like cockpit/recess cutout solid via variational B-spline (y >= 0) for CSG subtraction!
function buildCockpitCutoutSurface() {
  const uVals = [0, 0.5, 1.0]
  const vVals = [0, 0.25, 0.5, 0.75, 1.0]
  const x0 = 0.3
  const x1 = 1.6
  const yMax = 0.48
  const zBot = 0.14
  const zTop = 0.38
  const groups = uVals.map((u, idx) => {
    const x = x0 + (x1 - x0) * u
    const samples = []
    const targets = []
    for (const v of vVals) {
      let y, z
      if (v <= 0.5) {
        y = yMax * (v / 0.5)
        z = zBot
      } else {
        y = yMax
        z = zBot + (zTop - zBot) * ((v - 0.5) / 0.5)
      }
      samples.push({ u, v, weight: 5e6 })
      targets.push([x, y, z])
    }
    return { kind: "section", name: `ck_${idx}`, samples, targets }
  })
  const spec = {
    uSpans: 2,
    vSpansPerPanel: [2, 2],
    chines: [{ v: 0.5, mode: "hard" }],
    symmetry: { edge: "v0", axis: 1, value: 0 },
    groups,
  }
  const model = ns.setupParametricVariationalSurface(spec)
  return model.evaluate(model.baselineTargets).surface
}

const surface = buildWarpedPlaningSurface()
const solid = ns.createSolidSDF(surface)
const bdSolid = ns.createSolidSDF(buildBridgedeckSurface())
const ckSolid = ns.createSolidSDF(buildCockpitCutoutSurface())

// 1. Medium-resolution bricks
const brickMed = solid.bakeBrick({ dims: [24, 8, 8], padding: 0.22, epsSdf: 0.12 })
const symAxisMed = brickMed.symmetry ? brickMed.symmetry.axis : -1
const bdBrickMed = bdSolid.bakeBrick({ dims: [12, 8, 6], padding: 0.18, epsSdf: 0.12 })
const ckBrickMed = ckSolid.bakeBrick({ dims: [8, 6, 6], padding: 0.16, epsSdf: 0.12 })

// 2. Compact bricks for exhaustive G4 central-FD `@grad`
const brickSmall = solid.bakeBrick({ dims: [6, 4, 4], padding: 0.25, epsSdf: 0.18 })
const symAxisSmall = brickSmall.symmetry ? brickSmall.symmetry.axis : -1
const bdBrickSmall = bdSolid.bakeBrick({ dims: [5, 4, 4], padding: 0.22, epsSdf: 0.18 })
const bdSymAxisSmall = bdBrickSmall.symmetry ? bdBrickSmall.symmetry.axis : -1

// Single-brick fixtures (unchanged)
const poseMono = {
  cg: [0.15, -0.05, 0.08],
  pivot: [0.05, 0.0, -0.02],
  roll: 0.12,
  pitch: 0.07,
  yaw: -0.09,
  demihullOffset: 0.0,
}

const poseCat = {
  cg: [0.1, 0.02, 0.04],
  pivot: [0.0, 0.0, 0.0],
  roll: -0.08,
  pitch: 0.05,
  yaw: 0.06,
  demihullOffset: 0.85,
}

const ptsMono = [
  [0.0, 0.0, -0.10],
  [0.4, 0.42, -0.04],
  [0.4, -0.42, -0.04],
  [-2.2, 0.18, 0.05],
  [2.6, 0.55, 0.15],
  [0.0, 1.35, 0.10],
  [-4.1, -0.9, -0.8],
  [1.2, -0.15, 0.32],
]

const ptsCat = [
  [0.2, 0.85, -0.08],
  [0.2, -0.85, -0.08],
  [0.5, 0.42, -0.05],
  [0.5, 1.32, 0.02],
  [0.5, -1.32, 0.02],
  [-1.8, -0.65, 0.12],
]

const epsMed = 0.12
const outMonoF64 = ptsMono.map((p) => encodeSample(brickMed.sample(p, { pose: poseMono })))
const outCatF64 = ptsCat.map((p) => encodeSample(brickMed.sample(p, { pose: poseCat })))
const outMonoChi = ptsMono.map((p) => brickMed.sample(p, { pose: poseMono, epsSdf: epsMed }).chi)
const outCatChi = ptsCat.map((p) => brickMed.sample(p, { pose: poseCat, epsSdf: epsMed }).chi)

// Single-brick G4 grad fixture
const epsSmall = 0.22
const poseGrad = {
  cg: [0.12, -0.04, 0.06],
  pivot: [0.03, 0.01, -0.02],
  roll: 0.11,
  pitch: 0.06,
  yaw: -0.08,
  demihullOffset: 0.72,
}
const ptsGrad = [
  [0.35, 0.95, -0.06],
  [0.65, -1.08, -0.02],
  [-1.25, 0.55, 0.03],
  [1.45, -0.35, -0.09],
  [0.10, 1.85, 0.04],
]

let volExpected = 0
for (const p of ptsGrad) {
  const s = brickSmall.sample(p, { pose: poseGrad, epsSdf: epsSmall })
  const subW = Math.min(1, Math.max(0, 0.5 - p[2] / (2 * epsSmall)))
  volExpected += s.chi * subW * (1 + 0.1 * p[0])
}

// 4. Multi-brick CSG craft atlas fixture:
//    Comp 0: catamaran demihull (`demiOff = 0.85`)
//    Comp 1: arched bridgedeck wetdeck tunnel (`csgOp = 1` C2 smooth union, `smoothK = 0.08`)
//    Comp 2: recessed cockpit cutout (`csgOp = 3` C2 smooth subtract, `smoothK = 0.04`)
//    Comp 3: inactive slot (`active = false`)
const off0 = 0
const off1 = brickMed.coeffs.length
const off2 = off1 + bdBrickMed.coeffs.length
const atlasF64 = [...brickMed.coeffs, ...bdBrickMed.coeffs, ...ckBrickMed.coeffs]
const atlasF32 = [...brickMed.toFloat32Coeffs(), ...bdBrickMed.toFloat32Coeffs(), ...ckBrickMed.toFloat32Coeffs()]

const smoothKDeck = 0.08
const smoothKCut = 0.04
const craftCompsEncoded = [
  encodeCraftComp({ atlasOffset: off0, brick: brickMed, csgOp: 0, demiOff: 0.85, smoothK: 0.0, active: true }),
  encodeCraftComp({ atlasOffset: off1, brick: bdBrickMed, csgOp: 1, demiOff: 0.0, smoothK: smoothKDeck, active: true }),
  encodeCraftComp({ atlasOffset: off2, brick: ckBrickMed, csgOp: 3, demiOff: 0.0, smoothK: smoothKCut, active: true }),
  encodeCraftComp({ atlasOffset: off0, brick: brickMed, csgOp: 0, demiOff: 0.0, smoothK: 0.0, active: false }),
]

const craftCg = [0.1, 0.02, 0.04]
const craftRoll = -0.08
const craftPitch = 0.05
const craftYaw = 0.06
const craftQuat = eulerToQuat(craftRoll, craftPitch, craftYaw)

const poseHullCsg = { cg: craftCg, pivot: [0, 0, 0], roll: craftRoll, pitch: craftPitch, yaw: craftYaw, demihullOffset: 0.85 }
const poseDeckCsg = { cg: craftCg, pivot: [0, 0, 0], roll: craftRoll, pitch: craftPitch, yaw: craftYaw, demihullOffset: 0.0 }

const ptsCraft = [
  [0.2, 0.0, -0.02],   // open wetdeck tunnel air gap underneath bridgedeck!
  [0.2, 0.0, 0.16],    // inside bridgedeck solid above tunnel roof
  [0.2, 0.55, 0.07],   // starboard hull-to-bridgedeck C2 smooth-union fillet zone!
  [0.2, -0.55, 0.07],  // port mirrored hull-to-bridgedeck C2 smooth-union fillet zone!
  [0.9, 0.15, 0.21],   // inside smooth-subtracted cockpit recess (carved out -> phi > 0)!
  [0.9, 0.49, 0.18],   // cockpit wall smooth-subtract fillet!
  [0.2, 0.85, -0.08],  // deep inside starboard demihull (bridgedeck & cockpit AABB skipped!)
  [-3.8, 0.0, -0.5],   // far exterior (ALL components AABB-skipped in sampleCraftChi4!)
]

const outCraftPhi = []
const outCraftChi = []
for (const p of ptsCraft) {
  const s0 = brickMed.sample(p, { pose: poseHullCsg })
  const s1 = bdBrickMed.sample(p, { pose: poseDeckCsg })
  const s2 = ckBrickMed.sample(p, { pose: poseDeckCsg })
  const u01 = csgSmoothUnionSample(s0, s1, smoothKDeck)
  const u012 = csgSmoothSubtractSample(u01, s2, smoothKCut)
  outCraftPhi.push(encodeSample(u012))
  outCraftChi.push(ns.smoothstepCutCellChi(u012.phi, epsMed)[0])
}

// 4b. Chained-union AABB early-out regression test (reviewer's exact 3-brick repro + 4-brick multi-union sweep):
//     Verifies `sampleCraftChi4` AABB skip matches an un-skipped exact CSG oracle when an earlier sharp/smooth union
//     is followed by one or more downstream smooth unions (`epsPlusRemUnionK` suffix-sum invariant).
function makeConstBrick2x2x2(origin, val) {
  const coeffs = new Float64Array(64).fill(val)
  return {
    nx: 2,
    ny: 2,
    nz: 2,
    origin,
    spacing: [1, 1, 1],
    symmetry: null,
    coeffs,
    toFloat32Coeffs: () => Float32Array.from(coeffs),
    sampleExactNoSkip: (p) => {
      const ex = p[0] < origin[0] ? origin[0] - p[0] : p[0] > origin[0] + 1 ? p[0] - (origin[0] + 1) : 0
      const ey = p[1] < origin[1] ? origin[1] - p[1] : p[1] > origin[1] + 1 ? p[1] - (origin[1] + 1) : 0
      const ez = p[2] < origin[2] ? origin[2] - p[2] : p[2] > origin[2] + 1 ? p[2] - (origin[2] + 1) : 0
      return val + Math.hypot(ex, ey, ez)
    },
  }
}

const rBrick0 = makeConstBrick2x2x2([0.0, 0.0, 0.0], 0.375)
const rBrick1 = makeConstBrick2x2x2([0.625, 0.0, 0.0], 0.0)   // dist=0.125 from (0.5, 0.5, 0.5)
const rBrick2 = makeConstBrick2x2x2([-0.625, 0.0, 0.0], 0.0)  // dist=0.125 from (0.5, 0.5, 0.5)
const rBrick3 = makeConstBrick2x2x2([0.0, 0.65, 0.0], 0.0)    // dist=0.150 from (0.5, 0.5, 0.5)
const rAtlasF32 = [
  ...rBrick0.toFloat32Coeffs(),
  ...rBrick1.toFloat32Coeffs(),
  ...rBrick2.toFloat32Coeffs(),
  ...rBrick3.toFloat32Coeffs(),
]
const rComps3 = [
  encodeCraftComp({ atlasOffset: 0, brick: rBrick0, csgOp: 0, active: true }),
  encodeCraftComp({ atlasOffset: 64, brick: rBrick1, csgOp: 0, smoothK: 0.0, active: true }),
  encodeCraftComp({ atlasOffset: 128, brick: rBrick2, csgOp: 1, smoothK: 0.25, active: true }),
  encodeCraftComp({ atlasOffset: 192, brick: rBrick3, csgOp: 1, smoothK: 0.0, active: false }),
]
const rComps4 = [
  encodeCraftComp({ atlasOffset: 0, brick: rBrick0, csgOp: 0, active: true }),
  encodeCraftComp({ atlasOffset: 64, brick: rBrick1, csgOp: 1, smoothK: 0.18, active: true }),
  encodeCraftComp({ atlasOffset: 128, brick: rBrick2, csgOp: 1, smoothK: 0.22, active: true }),
  encodeCraftComp({ atlasOffset: 192, brick: rBrick3, csgOp: 1, smoothK: 0.20, active: true }),
]
const rEps = 0.125
const rPts = [
  [0.5, 0.5, 0.5],     // reviewer's exact repro: expected chi = 2/27 = 0.074074074...
  [0.5, 0.5, 1.05],    // outside comp0 slightly, near comp1/comp2
  [0.5, 1.15, 0.5],    // outside comp0 & comp1/2 in y, inside comp3
  [-0.75, 0.5, 0.5],   // far outside comp0 (tests Component-0 skip0Thresh with chained smooth unions!)
  [0.5, 0.5, 1.35],    // far exterior (all skipped -> chi = 0)
  [0.48, 0.58, 0.45],  // triple smooth-union overlap zone
  [0.52, -0.10, 0.5],  // outside all 4 boxes in y, within smoothK pull-down zone
  [0.50, 0.50, -0.12], // near bottom edge of all 4 boxes
]
const idQuat = [1, 0, 0, 0]
const zeroCg = [0, 0, 0]
const outRepro3Chi = rPts.map((p) => {
  const p0 = rBrick0.sampleExactNoSkip(p)
  const p1 = rBrick1.sampleExactNoSkip(p)
  const p2 = rBrick2.sampleExactNoSkip(p)
  const u01 = Math.min(p0, p1)
  const u012 = csgSmoothUnionSample({ phi: u01, grad: [0, 0, 0] }, { phi: p2, grad: [0, 0, 0] }, 0.25).phi
  return ns.smoothstepCutCellChi(u012, rEps)[0]
})
const outRepro4Chi = rPts.map((p) => {
  const p0 = rBrick0.sampleExactNoSkip(p)
  const p1 = rBrick1.sampleExactNoSkip(p)
  const p2 = rBrick2.sampleExactNoSkip(p)
  const p3 = rBrick3.sampleExactNoSkip(p)
  const u01 = csgSmoothUnionSample({ phi: p0, grad: [0, 0, 0] }, { phi: p1, grad: [0, 0, 0] }, 0.18).phi
  const u012 = csgSmoothUnionSample({ phi: u01, grad: [0, 0, 0] }, { phi: p2, grad: [0, 0, 0] }, 0.22).phi
  const u0123 = csgSmoothUnionSample({ phi: u012, grad: [0, 0, 0] }, { phi: p3, grad: [0, 0, 0] }, 0.20).phi
  return ns.smoothstepCutCellChi(u0123, rEps)[0]
})

// 5. Two-brick C2 smooth-union exhaustive G4 `@grad` fixture
const smoothKGrad = 0.14
const epsCsgGrad = 0.22
const poseDeckGrad = {
  cg: [0.12, -0.04, 0.06],
  pivot: [0.02, -0.01, 0.01],
  roll: 0.11,
  pitch: 0.06,
  yaw: -0.08,
  demihullOffset: 0.0,
}
const ptsCsgGrad = [
  [0.35, 0.52, 0.06],   // active smooth-union fillet band between demihull & bridgedeck!
  [0.55, -0.48, 0.09],  // port mirrored smooth-union fillet band!
  [0.15, 0.12, 0.08],   // wetdeck tunnel roof cut-cell!
  [0.65, 0.92, -0.04],  // demihull cut-cell!
  [-1.05, 0.55, 0.02],  // bow demihull cut-cell!
]

let csgVolExpected = 0
for (const p of ptsCsgGrad) {
  const sa = brickSmall.sample(p, { pose: poseGrad })
  const sb = bdBrickSmall.sample(p, { pose: poseDeckGrad })
  const phi = csgSmoothUnionSample(sa, sb, smoothKGrad).phi
  const chi = ns.smoothstepCutCellChi(phi, epsCsgGrad)[0]
  const subW = Math.min(1, Math.max(0, 0.5 - p[2] / (2 * epsCsgGrad)))
  csgVolExpected += chi * subW * (1 + 0.1 * p[0])
}

const probs = [
  {
    id: "brick_sample_f64",
    tol: 1e-11,
    max_dispatches: 1,
    max_w_dyn: 1925,
    tests: [
      {
        in: [
          Array.from(brickMed.coeffs),
          ptsMono.map(vec3),
          tuple(brickMed.nx, brickMed.ny, brickMed.nz),
          symAxisMed,
          encodeGeom(brickMed),
          encodePose(poseMono),
        ],
        out: outMonoF64,
      },
      {
        in: [
          Array.from(brickMed.coeffs),
          ptsCat.map(vec3),
          tuple(brickMed.nx, brickMed.ny, brickMed.nz),
          symAxisMed,
          encodeGeom(brickMed),
          encodePose(poseCat),
        ],
        out: outCatF64,
      },
    ],
  },
  {
    id: "brick_chi_f32",
    tol: 1e-6,
    max_dispatches: 1,
    max_w_dyn: 315,
    tests: [
      {
        in: [
          Array.from(brickMed.toFloat32Coeffs()),
          ptsMono.map(vec3),
          tuple(brickMed.nx, brickMed.ny, brickMed.nz),
          symAxisMed,
          encodeGeom(brickMed),
          encodePose(poseMono),
          epsMed,
        ],
        out: outMonoChi,
      },
      {
        in: [
          Array.from(brickMed.toFloat32Coeffs()),
          ptsCat.map(vec3),
          tuple(brickMed.nx, brickMed.ny, brickMed.nz),
          symAxisMed,
          encodeGeom(brickMed),
          encodePose(poseCat),
          epsMed,
        ],
        out: outCatChi,
      },
    ],
  },
  {
    id: "brick_cutcell_volume_f64",
    tol: 1e-11,
    max_dispatches: 3,
    max_w_dyn: 25,
    tests: [
      {
        in: [
          Array.from(brickSmall.coeffs),
          ptsGrad.map(vec3),
          tuple(brickSmall.nx, brickSmall.ny, brickSmall.nz),
          symAxisSmall,
          encodeGeom(brickSmall),
          encodePose(poseGrad),
          epsSmall,
        ],
        out: volExpected,
      },
    ],
  },
  {
    id: "craft_csg_phi_f64",
    tol: 1e-11,
    max_dispatches: 1,
    max_w_dyn: 5100,
    tests: [
      {
        in: [atlasF64, ptsCraft.map(vec3), craftCompsEncoded, vec3(craftCg), quat2x2(craftQuat)],
        out: outCraftPhi,
      },
    ],
  },
  {
    id: "craft_csg_chi_f32",
    tol: 1e-6,
    max_dispatches: 1,
    max_w_dyn: 1020,
    tests: [
      {
        in: [atlasF32, ptsCraft.map(vec3), craftCompsEncoded, vec3(craftCg), quat2x2(craftQuat), epsMed],
        out: outCraftChi,
      },
      {
        in: [rAtlasF32, rPts.map(vec3), rComps3, vec3(zeroCg), quat2x2(idQuat), rEps],
        out: outRepro3Chi,
      },
      {
        in: [rAtlasF32, rPts.map(vec3), rComps4, vec3(zeroCg), quat2x2(idQuat), rEps],
        out: outRepro4Chi,
      },
    ],
  },
  {
    id: "csg_smooth_union_volume_f64",
    tol: 1e-11,
    max_dispatches: 3,
    max_w_dyn: 26,
    tests: [
      {
        in: [
          [...brickSmall.coeffs, ...bdBrickSmall.coeffs],
          ptsCsgGrad.map(vec3),
          jint(0),
          tuple(brickSmall.nx, brickSmall.ny, brickSmall.nz),
          symAxisSmall,
          encodeGeom(brickSmall),
          encodePose(poseGrad),
          jint(brickSmall.coeffs.length),
          tuple(bdBrickSmall.nx, bdBrickSmall.ny, bdBrickSmall.nz),
          bdSymAxisSmall,
          encodeGeom(bdBrickSmall),
          encodePose(poseDeckGrad),
          smoothKGrad,
          epsCsgGrad,
        ],
        out: csgVolExpected,
      },
    ],
  },
]

const outPath = path.join(ROOT, "lam_sdf_brick", "problems.json")
fs.writeFileSync(outPath, JSON.stringify(probs, null, 2) + "\n")
console.log(
  `Wrote ${outPath}: atlas=${atlasF64.length} coeffs (hull=${brickMed.coeffs.length}, deck=${bdBrickMed.coeffs.length}, cockpit=${ckBrickMed.coeffs.length}), ` +
    `csgGrad=(${brickSmall.coeffs.length}+${bdBrickSmall.coeffs.length} coeffs), csgVol=${csgVolExpected.toFixed(12)}`,
)
