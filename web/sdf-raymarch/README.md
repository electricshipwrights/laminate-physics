# WebGL2 Native Browser SDF Hull & 6DOF Free-Surface Raymarcher

Native browser WebGL2 (GLSL ES 3.00) port of `lam_sdf_brick/sdf_raymarch.{lam,lay}` (`render_two_level_sdf`) and `stdlib/sdf_brick.lam`. Runs directly on the browser GPU with zero build step and zero external JS dependencies.

## Features

- **Format-v2 two-level SDF bricks:** Packs sparse `blockSize³` fine pools (`pool.bin`), block slot tables (`blocks.bin`), coarse grids (`coarse.bin`), and optional `@grad` adjoint buffers into lossless `R32F` / `R32I` WebGL2 2D atlas textures (`texelFetch`, no float-linear extension required).
- **C¹ quadratic B-spline SDF & SE(3) 6DOF pose:** Exact analytical value and gradient, symmetry-plane and catamaran demihull folding, over-relaxed sphere tracing (`omega = 1.30`) with overshoot backtracking and 4-step bisection, 4-tap SDF AO, and 40-step Inigo Quilez triangulated soft shadows.
- **All 6 shader modes:** `shaded`, `cutcell` (Amanatides–Woo 3D DDA voxel shell), `cutaway` (anti-aliased SDF contour slice), `zebra` (fairness reflections), `diag` (fine/coarse + `8³` block edges + eikonal error), and `adjoint` (`dJ/dphi` heatmap).
- **Time-stepped 6DOF simulation traces & dynamic free surfaces:** Plays back full 6DOF rigid-body motion (`cg` + quaternion SLERP or Euler ZYX) together with time-stepped 2D free-surface elevation grids `eta(x, y, t)` interpolated across consecutive steps (`uWaveTexA` / `uWaveTexB`), rendered with Beer–Lambert underwater refraction, wavy planar hull reflections, dual-lobe GGX sun glints, subsurface crest scattering, and waterline/crest foam.

## Quickstart

Serve the repository root with any static HTTP server (so both the WebGL2 app and `validation/bricks/*.json` are reachable):

```bash
cd /Users/avibryant/projects/laminate-physics
python3 -m http.server 8787
```

Then open `http://localhost:8787/web/sdf-raymarch/` in Chrome, Safari, or Firefox.

You can also load a specific brick, trace, or render mode via query parameters:

```
http://localhost:8787/web/sdf-raymarch/?brick=repo:dtmb5415&scenario=oblique-waves
http://localhost:8787/web/sdf-raymarch/?brick=../../validation/bricks/kcs.json&mode=cutaway&paused=1&ssaa=2
http://localhost:8787/web/sdf-raymarch/?trace=./my_run.6dof.json
```

Or drag and drop local `.json` + `.blocks.bin` + `.pool.bin` + `.coarse.bin` and `sequence.json` / `.6dof.json` / `.wave.json` + `.wave.bin` files directly onto the viewport.

## Packing a `lamx` CFD Snapshot Directory

To pack a `lamx` `sequence.json` directory into a single-fetch `.6dof.json` + `.waves.bin` bundle:

```bash
python3 web/sdf-raymarch/tools/pack_trace.py /path/to/snaps -o /tmp/trace/run \
  --brick ../../validation/bricks/wigley_kajitani.json
```

## Module Layout

- `src/shaders.js` — GLSL ES 3.00 vertex & fragment raymarching shaders
- `src/sdf_brick.js` — Format-v2 SDF brick loader, validator, 2D texture packer, CPU reference evaluator, and procedural demo brick baker
- `src/trace_6dof.js` — 6DOF trace loader (`.6dof.json`, `sequence.json`, `.wave.json`), quaternion SLERP + wave interpolator, and coupled 6DOF seakeeping demo generator
- `src/raymarch_gl.js` — Reusable `WebGLSdfRaymarcher` class
- `src/app.js`, `index.html`, `style.css` — Interactive browser viewer
- `tools/pack_trace.py` — Converter from `lamx` snapshot sequences to single-fetch browser trace bundles
- `tests/verify_math.mjs` — Node.js parity & unit tests against real `validation/bricks/` data
