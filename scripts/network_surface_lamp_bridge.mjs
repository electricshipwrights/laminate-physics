#!/usr/bin/env node
/**
 * Live `network-surface` <-> `hull_cad.lamp` Bridge CLI
 * =====================================================
 *
 * Imports a live parametric hull family from `../network-surface` (`HULL_ZOO`),
 * evaluates its `setupParametricVariationalSurface` specification at user-supplied
 * parameters, and pipes it directly into `scripts/export_hull_cad_step_and_bridge.py`
 * (`hull_cad.lamp` on C99 + Apple Silicon Metal GPU) to produce:
 *   - Exact zero-tessellation ISO 10303-21 AP214 NURBS STEP (`chi = 2`)
 *   - Watertight binary STL
 *   - Two-level `formatVersion: 2` Metal GPU `SDFBrick`
 *
 * Usage:
 *   node --import ../network-surface/scripts/ts-loader.mjs scripts/network_surface_lamp_bridge.mjs \
 *     --hull warped-planing --params 18,24,0.22 --out-dir /tmp/my_hull
 */
import { execFileSync } from "node:child_process"
import { mkdtempSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { dirname, join, resolve } from "node:path"
import { fileURLToPath, pathToFileURL } from "node:url"

const __dirname = dirname(fileURLToPath(import.meta.url))
const ROOT = resolve(__dirname, "..")
const NS_ROOT = resolve(ROOT, "..", "network-surface")

function parseArgs(argv) {
  const out = { hull: "warped-planing", params: null, outDir: "", hFine: "0.03", hCoarse: "0.12" }
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a === "--hull" && argv[i + 1]) out.hull = argv[++i]
    else if (a === "--params" && argv[i + 1]) out.params = argv[++i].split(",").map(Number)
    else if (a === "--out-dir" && argv[i + 1]) out.outDir = argv[++i]
    else if (a === "--h-fine" && argv[i + 1]) out.hFine = argv[++i]
    else if (a === "--h-coarse" && argv[i + 1]) out.hCoarse = argv[++i]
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

const theta = args.params && args.params.length === 3
  ? args.params
  : fam.params.map((p) => p.defaultValue)

const specObj = fam.buildSpec(theta)
const model = setupParametricVariationalSurface(specObj)
const baseSurf = model.baselineEvaluation.surface

// Extract dynamic fading-chine & round-bilge settings directly from the live spec
let fadeV = -1.0, fadeU0 = 0.2, fadeU1 = 0.65, fadeTanW = 0.0, fadeCurvW = 0.0
for (const ch of specObj.chines ?? []) {
  if (ch.mode === "fading") {
    fadeV = ch.v
    fadeTanW = ch.tangentWeight ?? 500.0
    fadeCurvW = ch.curvatureWeight ?? 0.0
    if (typeof ch.sharpness === "function") {
      let u0 = 0.0, u1 = 1.0
      for (let k = 0; k <= 200; k++) {
        const u = k / 200
        if (ch.sharpness(u) <= 1e-6) u0 = u
        if (ch.sharpness(u) < 1.0 - 1e-6) u1 = u
      }
      fadeU0 = u0
      fadeU1 = Math.max(u0 + 0.01, u1)
    }
  }
}

const sym = specObj.symmetry ?? null
const symEdge = sym ? (sym.edge === "v0" ? 0 : 1) : -1
const symAxis = sym ? sym.axis : 1
const symValue = sym ? sym.value : 0.0
const rbAxis = sym?.roundBilge ? sym.roundBilge.axis : -1
const rbWeight = sym?.roundBilge?.weight ?? 1e7

const cU = [], cV = [], cW = [], cSide = [], targets = []
for (const g of specObj.groups) {
  for (let i = 0; i < g.samples.length; i++) {
    cU.push(g.samples[i].u)
    cV.push(g.samples[i].v)
    cW.push(g.samples[i].weight)
    cSide.push(g.samples[i].side ?? 1)
    targets.push(g.targets[i])
  }
}

const nu = baseSurf.nu
const nv = baseSurf.nv
const payload = {
  id: fam.id,
  theta,
  nu,
  nv,
  uKnots: Array.from(baseSurf.uKnots),
  vKnots: Array.from(baseSurf.vKnots),
  stretchWeight: specObj.stretchWeight ?? 0.05,
  chine: fadeV > 0 ? { v: fadeV, mode: "fading", fadeU0, fadeU1 } : null,
  fadeTangentWeight: fadeTanW,
  fadeCurvatureWeight: fadeCurvW,
  symmetry: sym,
  rbWeight,
  cU,
  cV,
  cW,
  cSide,
  targets,
}

const tmp = mkdtempSync(join(tmpdir(), "ns-lamp-bridge-"))
try {
  const specPath = join(tmp, `${fam.id}.json`)
  writeFileSync(specPath, JSON.stringify(payload))
  const pyArgs = [
    join(ROOT, "scripts", "export_hull_cad_step_and_bridge.py"),
    "--spec-json", specPath,
    "--h-fine", args.hFine,
    "--h-coarse", args.hCoarse,
    "--no-video",
  ]
  if (args.outDir) pyArgs.push("--out-dir", args.outDir)
  const out = execFileSync("python3", pyArgs, { encoding: "utf-8", stdio: ["ignore", "pipe", "inherit"] })
  process.stdout.write(out)
} finally {
  rmSync(tmp, { recursive: true, force: true })
}
