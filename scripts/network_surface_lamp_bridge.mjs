#!/usr/bin/env node
/**
 * Live `network-surface` <-> `lamx hull solve` Bridge CLI
 * =======================================================
 *
 * Imports a live parametric hull family from `../network-surface` (`HULL_ZOO`),
 * evaluates its `setupParametricVariationalSurface` specification at user-supplied
 * parameters, serializes it to a canonical `.vbs.json` (`VbsHullSpec`), and invokes
 * native Rust `lamx hull solve` (`lam_cad/hull_cad.lay` on C99 + Apple Silicon Metal GPU)
 * to produce:
 *   - Watertight binary STL
 *   - Two-level `formatVersion: 2` Metal GPU `SDFBrick`
 *
 * Usage:
 *   node --import ../network-surface/scripts/ts-loader.mjs scripts/network_surface_lamp_bridge.mjs \
 *     --hull warped-planing --params 18,24,0.22 --out-dir /tmp/my_hull
 */
import { execFileSync } from "node:child_process"
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { dirname, join, resolve } from "node:path"
import { fileURLToPath, pathToFileURL } from "node:url"

const __dirname = dirname(fileURLToPath(import.meta.url))
const ROOT = resolve(__dirname, "..")
const NS_ROOT = process.env.NETWORK_SURFACE_DIR
  ? resolve(process.env.NETWORK_SURFACE_DIR)
  : resolve(ROOT, "..", "network-surface")

function parseArgs(argv) {
  const out = { hull: "warped-planing", params: null, outDir: "", hFine: "0.03" }
  const needVal = (flag, idx) => {
    if (idx + 1 >= argv.length || argv[idx + 1].startsWith("--")) {
      console.error(`Missing value for flag ${flag}`)
      process.exit(2)
    }
    return argv[idx + 1]
  }
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a === "--hull") { out.hull = needVal(a, i); i++ }
    else if (a === "--params") { out.params = needVal(a, i).split(",").map(Number); i++ }
    else if (a === "--out-dir") { out.outDir = needVal(a, i); i++ }
    else if (a === "--h-fine") { out.hFine = needVal(a, i); i++ }
    else if (a === "--h-coarse") {
      // Deprecated flag: coarse spacing is derived automatically by `lamx hull solve`.
      needVal(a, i)
      i++
    }
    else {
      console.error(`Unknown argument: ${a}`)
      process.exit(2)
    }
  }
  return out
}

const args = parseArgs(process.argv.slice(2))
const { HULL_ZOO } = await import(pathToFileURL(join(NS_ROOT, "zoo.ts")).href)
const { setupParametricVariationalSurface } = await import(pathToFileURL(join(NS_ROOT, "src", "index.ts")).href)

const fam = HULL_ZOO.find((f) => f.id === args.hull)
if (!fam) {
  console.error(`Unknown hull ${JSON.stringify(args.hull)}; available: ${HULL_ZOO.map((f) => f.id).join(", ")}`)
  process.exit(1)
}

let theta
if (args.params !== null) {
  if (args.params.length !== fam.params.length || !args.params.every((v) => Number.isFinite(v))) {
    console.error(
      `Invalid --params for ${fam.id}: expected ${fam.params.length} finite numbers ` +
      `(${fam.params.map((p) => p.name ?? p.id).join(", ")}), got ${JSON.stringify(args.params)}`
    )
    process.exit(2)
  }
  theta = args.params
} else {
  theta = fam.params.map((p) => p.defaultValue)
}

const specObj = fam.buildSpec(theta)
const model = setupParametricVariationalSurface(specObj)
const baseSurf = model.baselineEvaluation.surface

// Extract primary chine setting directly from the live spec (`VbsHullSpec` supports 1 chine)
const allChines = specObj.chines ?? []
if (allChines.length > 1) {
  console.error(
    `Warning: hull ${fam.id} defines ${allChines.length} chines; VbsHullSpec supports 1, using the first.`
  )
}
let chineSpec = null
if (allChines.length > 0) {
  const ch = allChines[0]
  if (ch.mode === "fading") {
    let fadeU0 = 0.2
    let fadeU1 = 0.65
    if (typeof ch.sharpness === "function") {
      // Exact transition interval [u0, u1]: u0 = last u with sharpness <= 0, u1 = first u with sharpness >= 1
      let u0 = 0.0, u1 = 1.0, foundU1 = false
      const steps = 1000
      for (let k = 0; k <= steps; k++) {
        const u = k / steps
        const s = ch.sharpness(u)
        if (s <= 1e-6) u0 = u
        if (!foundU1 && s >= 1.0 - 1e-6) {
          u1 = u
          foundU1 = true
        }
      }
      fadeU0 = u0
      fadeU1 = Math.max(u0 + 0.01, u1)
    }
    chineSpec = {
      v: ch.v,
      mode: "fading",
      fade_u0: fadeU0,
      fade_u1: fadeU1,
      tangent_weight: specObj.fadeTangentWeight ?? ch.tangentWeight ?? 500.0,
      curvature_weight: specObj.fadeCurvatureWeight ?? ch.curvatureWeight ?? 0.0,
    }
  } else if (ch.mode === "hard") {
    chineSpec = { v: ch.v, mode: "hard" }
  }
}

const sym = specObj.symmetry ?? null
const parseAxis = (a, fallback) =>
  a === 0 || a === "x" ? 0 : a === 1 || a === "y" ? 1 : a === 2 || a === "z" ? 2 : fallback
const rbAxis = sym?.roundBilge ? parseAxis(sym.roundBilge.axis, 2) : -1
const rbWeight = sym?.roundBilge?.weight ?? 1e7

const constraints = []
for (const g of specObj.groups) {
  for (let i = 0; i < g.samples.length; i++) {
    constraints.push({
      u: g.samples[i].u,
      v: g.samples[i].v,
      weight: g.samples[i].weight,
      side: g.samples[i].side ?? 1,
      target: g.targets[i],
    })
  }
}

const payload = {
  id: fam.id,
  nu: baseSurf.nu,
  nv: baseSurf.nv,
  u_knots: Array.from(baseSurf.uKnots),
  v_knots: Array.from(baseSurf.vKnots),
  stretch_weight: specObj.stretchWeight ?? 0.05,
  chine: chineSpec,
  symmetry: sym
    ? {
        edge: sym.edge === "v0" || sym.edge === 0 ? 0 : 1,
        axis: sym.axis === "y" || sym.axis === 1 ? 1 : sym.axis === "x" || sym.axis === 0 ? 0 : 2,
        value: sym.value ?? 0.0,
        round_bilge_axis: rbAxis,
        round_bilge_weight: rbWeight,
      }
    : null,
  cap_deck: true,
  cap_transom: true,
  cap_bow: false,
  constraints,
}

function findLamxBin() {
  if (process.env.LAMX_BIN && existsSync(process.env.LAMX_BIN)) return process.env.LAMX_BIN
  for (const rel of ["bazel-bin/crates/lamx/lamx", "target/release/lamx"]) {
    const p = join(ROOT, rel)
    if (existsSync(p)) return p
  }
  return "lamx"
}

const tmp = mkdtempSync(join(tmpdir(), "ns-lamx-bridge-"))
try {
  const specPath = join(tmp, `${fam.id}.vbs.json`)
  writeFileSync(specPath, JSON.stringify(payload))
  const outDir = args.outDir ? resolve(args.outDir) : resolve(process.cwd(), `${fam.id}_out`)
  mkdirSync(outDir, { recursive: true })
  const lamxArgs = [
    "hull",
    "solve",
    "--spec", specPath,
    "--stl", join(outDir, `${fam.id}.stl`),
    "--sdf", join(outDir, `${fam.id}.sdf`),
    "--h-fine", args.hFine,
    "--json",
  ]
  const out = execFileSync(findLamxBin(), lamxArgs, { encoding: "utf-8", stdio: ["ignore", "pipe", "inherit"] })
  process.stdout.write(out)
} finally {
  rmSync(tmp, { recursive: true, force: true })
}
