---
title: Differentiable Kochin Wave Resistance
category: Adjoint Optimization (@grad)
summary: Wave resistance of a quad-panel hull mesh with thin-ship source strengths, and its gradient with respect to every panel corner in one backward pass, for shape optimisation. Same physics as kochin.
---

# Differentiable Kochin Wave Resistance (`kochin_ad`)

Computes the steady wave resistance of a body given as quad panels, and the gradient of that
resistance with respect to the coordinates of every panel corner. Each panel carries a source (and
optionally a doublet) whose strength is set by a simple rule from the panel's own area and normal,
so moving a corner changes both where the panel is and how strong it is, and the gradient accounts
for both. One gradient call returns the sensitivity of resistance to the whole mesh.

It does not solve for the flow: the strength rule is an input. The thin-ship (Michell) rule,
source `-U * n_x` per unit area, suits slender hulls. For hulls that are not slender, or when
sinkage, trim or nonlinear waves matter, use `hullwave` and its `hullwave_grad` bundles.

`kochin_ad` or `kochin`: both compute the same resistance (they share the code). Use `kochin_ad`
when you have a quad mesh and want resistance from it in one call (`kochinMeshRw`), or want
gradients with respect to the mesh. Use `kochin` for the wave spectrum and the wave pattern behind
the body; `ad0_prep_panels` here produces the panel buffer that `kochin` takes.

## Conventions

- **Axes and units.** The water flows past the body toward `+x`: the bow is the low-`x` end. `y` is
  transverse, `z` is up. Use SI units (m, m/s, kg/m^3): resistance is in N and corner gradients in
  N/m. Everything is `f64` except `kochinCoeffsRwF32`.
- **Speed and modes.** `nu = g / U^2`. The resistance is an integral over wave modes labelled by
  `sigma >= 0` (unit m^-1/2), with `kappa = nu + sigma^2`, `kx = sqrt(nu * kappa)`,
  `ky = sigma * sqrt(kappa)`; `sigma = sqrt(nu) * tan(theta)` for a wave travelling at angle
  `theta` to the `x` axis. `sigmaWeights` is `M` pairs `(sigma, weight)`, 2 `f64` each, where the
  weights are those of the rule that integrates over `sigma` (for a midpoint rule, every weight is
  the node spacing). See Pitfalls for how many.
- **Mesh (`quadsWithMeta`).** 16 `f64` per panel: corners `p0, p1, p2, p3`, each `x, y, z`, then
  `sNx, sC, muEff, trMask`. List the corners in order around the panel, counter-clockwise when seen
  from the water, so that `(p2 - p0) x (p3 - p1)` points out of the hull. From these the kernels
  build
  - source strength `aSig = area * (sNx * n_x + sC)` in m^3/s. The thin-ship rule is `sNx = -U`,
    `sC = 0`. `sC` adds a source per unit area that does not depend on the panel's direction.
  - doublet strength `muEff * area * n`. Use `muEff = 0` for a bare hull.
  - `trMask`: 1 for a transom panel, 0 otherwise.
- **Gauss context (`glCtx`).** `{"grid": [9 x {"xi", "eta", "w"}], "surfaceZ": z}`. `grid` is the
  3x3 Gauss-Legendre rule on `[-1, 1]^2`: `xi` the outer loop and `eta` the inner loop over
  `(-s, 0, s)` with `s = sqrt(3/5) = 0.7745966692`, `w` the product of two of `(5/9, 8/9, 5/9)`.
  Copy it from the worked example. `surfaceZ` is the height of the undisturbed free surface in mesh
  coordinates. Any part of a panel above it is moved down onto it.
- **Coefficient form (`kochinCoeffsRw`).** `quads` is 12 `f64` per panel (the corners) and `coeffs`
  is 5 per panel: `aSig, aMuNx, aMuNy, aMuNz, trMask`, where `aMuN*` is doublet strength times
  `area * n`. Here the strengths are fixed numbers that do not follow the geometry.
  `kochinCoeffsRwF32` takes the same layouts in `f32` buffers (including `wakeSegs` and
  `sigmaWeights`) and returns `f32`; its `glCtx` and `waveParams` are the same JSON.
- **Body panels (`ad0` output, `ad1` input).** 41 `f64` per panel: `aSig, aMuNx, aMuNy, aMuNz,
  trMask`, then 9 quadrature samples `(x, y, z, w)`. The same layout as `bodyPanels` in `kochin`.
- **Wake segments (`wakeSegs`).** 8 `f64` per segment: `pa` (`x, y, z`), `pb` (`x, y, z`), then
  `gNy, gNz`. A segment is a straight piece of the trailing edge of a lifting surface, and
  `(gNy, gNz)` is circulation times segment length times the unit normal to the segment in the
  `y-z` plane (m^3/s). With no lifting surfaces pass one all-zero segment.
- **`waveParams`.** `{"_1": {"x": U, "y": rho, "z": g}, "_2": {"trWeight", "hollowLen", "ySym"}}`.
- **Transom closure.** For panels with `trMask > 0.5` the source term is multiplied by
  `trWeight * 3 * (sin(b) - b * cos(b)) / b^3` and delayed in phase by `b = kx * hollowLen / 2`.
  `trWeight = 0` removes the transom sources; `trWeight = 1` with `hollowLen = 0` treats them as
  ordinary panels. Without transom panels both values are ignored.
- **Symmetry (`ySym`).** With `ySym = true`, give only the `y >= 0` half of a body that is symmetric
  about `y = 0`; the kernels add the mirror image. With `ySym = false`, give every panel.
- **Mode adjoints (`ad1` output, `ad2` input).** 10 `f64` per mode: the mode's share of the
  resistance in N (the shares add up to the resistance), then `kx, ky, kappa`, the transom transfer
  `(trWeight * amplitude factor, phase)`, and the derivative of the share with respect to the mode's
  two complex amplitudes (4 values).
- **Gradient layouts.** Each gradient has the layout of the input it belongs to.
  - `out_quadsWithMeta` (from `run_grad` on `kochinMeshRw`): 16 per panel, the 12 corner
    derivatives then the derivatives with respect to `sNx, sC, muEff, trMask` (the last is always
    0).
  - `ad2_mesh_vertex_grad` output, and `out_quads` of the coefficient kernels: 12 per panel.
  - `out_coeffs`: 5 per panel. `out_wakeSegs`: 8 per segment. `out_sigmaWeights`: 2 per mode.
  - `out_waveParams` comes back inline as `{"_1": {"x": dU, "y": drho, "z": dg}, "_2":
    {"trWeight", "hollowLen"}}`, and `out_glCtx` inline with `surfaceZ` (and `grid`, which you can
    ignore).
- **Shared vertices.** Every panel holds its own copy of its corners. The derivative with respect
  to a mesh vertex shared by several panels is the sum of that vertex's entries in each of them.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `kochinMeshRw` | resistance and gradient, `@grad` | Wave resistance in N from `quadsWithMeta`. With `run_grad` it also returns the gradient with respect to every corner, every meta value, the wake segments, speed, density, gravity, transom settings and `surfaceZ`. The main entry point. |
| `kochinCoeffsRw` | resistance and gradient, `@grad` | Same resistance from corners and explicit coefficients in separate buffers. Use it when the strengths come from elsewhere (for example a panel solver) and you want separate gradients for geometry (`out_quads`, at fixed strengths) and strengths (`out_coeffs`). |
| `kochinCoeffsRwF32` | resistance and gradient, `@grad` | `kochinCoeffsRw` in single precision: about 4 times faster on a 672-panel hull, with resistance equal to 1e-7 and gradient to 2e-6 relative. Keep the mesh near the origin. |
| `ad0_prep_panels` | adjoint stage 0, `@grad` | Turns `quadsWithMeta` into body panels: the five coefficients and nine quadrature samples of each panel. |
| `ad1_mode_adjoints` | adjoint stage 1 | From body panels, each mode's share of the resistance and the derivative of that share with respect to the mode's amplitudes. |
| `ad2_mesh_vertex_grad` | adjoint stage 2 | Pulls the mode adjoints back through every panel to the gradient of resistance with respect to its four corners. |

## Pipeline

1. Panel the wetted surface with quads whose normals point into the water; for a symmetric hull
   panel the `y >= 0` half and set `ySym = true`. Write `quadsWithMeta` with thin-ship meta
   `(-U, 0, 0, trMask)`.
2. Write one all-zero wake segment (or the real ones), and the `sigmaWeights`.
3. `run_kernel` on `kochinMeshRw` gives the resistance. Increase the mode range and count until it
   stops changing.
4. For the gradient, either
   - `run_grad` on `kochinMeshRw`, with a flat `f64` buffer of `16 * P` passed as
     `grad_out: {"out_quadsWithMeta": id}`. No cotangent is needed: the output is a scalar.
   - or the three stages `ad0_prep_panels` -> `ad1_mode_adjoints` -> `ad2_mesh_vertex_grad`, passing
     each output buffer to the next. This gives the same corner gradients about 4 times faster, and
     the per-mode shares, but no gradients for meta, wake, or speed. The resistance is the sum of
     the first value of every mode in the `ad1` output.
5. To change the shape, read the corner gradients, add them up onto your own design variables
   (shared vertices, or a few smooth shape modes), take a step, and rewrite `quadsWithMeta`. Hold
   displacement fixed while you do, or the optimiser will shrink the hull: check each candidate with
   `hydrostatics`.
6. For the wave spectrum or wave pattern of any shape, pass the `ad0_prep_panels` output as
   `bodyPanels` to `k3_kochin_spectrum` and `k5_kelvin_wake` in `kochin`.

## Worked example

A single small panel deep under the surface behaves like a point source, for which everything has a
closed form. The panel is a 0.1 m square in the plane `x = 0`, facing upstream, centred 1 m down, in
fresh water at `U = 4` m/s, so `nu = 9.81 / 16 = 0.613125` and the thin-ship strength is
`Q = 4 * 0.01 = 0.04` m^3/s. A point source `Q` at depth `h` has
`R = rho * Q^2 * nu^2 / (4*pi) * exp(-nu*h) * (K0(nu*h) + K1(nu*h))` (`K0`, `K1` are modified
Bessel functions): 0.052516 N here, and the finite panel adds 0.05%.

The gradients follow from that formula:

- `R` is proportional to `rho`, so `d(R)/d(rho) = R / rho = 5.2516e-5`.
- Differentiating in `h` gives `d(R)/d(h) = -0.097193` N/m. Raising the free surface is the same as
  sinking the panel, so this is `d(R)/d(surfaceZ)`.
- `R` is proportional to `Q^2` and `Q` to `sNx`, so `d(R)/d(sNx) = 2 * R / sNx = -0.026258`.
- Moving a corner in `z` changes the panel height (0.1 m) and its mean depth. `Q` is proportional
  to height, so the two upper corners together give `2 * R / 0.1`, plus half the heave derivative
  `0.097193 / 2`: `0.54946` N/m each. The two lower corners give the opposite height term and the
  same depth term: `-0.50086` N/m each.
- Moving a corner in `x` tilts the panel without changing its area projected along the flow, and
  for a single flat panel the change of phase has no first-order effect, so the `x` gradients are
  zero.

The first mode (`sigma = 0.09375`) has `kappa = 0.621914`, `kx = 0.617504`, amplitude
`B = Q * exp(-kappa * h) = 0.021477`, and share
`rho * g^2 / (pi * U^4 * sqrt(nu)) * B^2 * sqrt(kappa / nu) * weight = 0.013311` N; the share is
quadratic in `B`, so its derivative with respect to each amplitude is `share / B = 0.61976`.

```json lamp-example
[
  {"note": "One panel, 16 f64: four corners, then meta (sNx, sC, muEff, trMask) = (-U, 0, 0, 0).",
    "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 16}, "save": {"qm": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$qm", "values": [0, -0.05, -1.05, 0, -0.05, -0.95, 0,
    0.05, -0.95, 0, 0.05, -1.05, -4.0, 0, 0, 0]}},
  {"note": "One all-zero wake segment: no lifting wake.", "tool": "alloc_buffer",
    "arguments": {"dtype": "f64", "length": 8}, "save": {"wake": "id"}},
  {"note": "16 midpoint nodes on sigma in [0, 3] as (sigma, weight) pairs.", "tool": "alloc_buffer",
    "arguments": {"dtype": "f64", "length": 32}, "save": {"sw": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$sw", "values": [0.09375, 0.1875, 0.28125, 0.1875,
    0.46875, 0.1875, 0.65625, 0.1875, 0.84375, 0.1875, 1.03125, 0.1875, 1.21875, 0.1875, 1.40625,
    0.1875, 1.59375, 0.1875, 1.78125, 0.1875, 1.96875, 0.1875, 2.15625, 0.1875, 2.34375, 0.1875,
    2.53125, 0.1875, 2.71875, 0.1875, 2.90625, 0.1875]}},
  {"note": "Wave resistance in N straight from the mesh.", "tool": "run_kernel",
    "arguments": {"bundle": "kochin_ad", "kernel": "kochinMeshRw", "inputs": {"quadsWithMeta": "$qm",
    "glCtx": {"grid": [{"xi": -0.7745966692, "eta": -0.7745966692, "w": 0.3086419753},
    {"xi": -0.7745966692, "eta": 0.0, "w": 0.4938271605}, {"xi": -0.7745966692, "eta": 0.7745966692,
    "w": 0.3086419753}, {"xi": 0.0, "eta": -0.7745966692, "w": 0.4938271605}, {"xi": 0.0, "eta": 0.0,
    "w": 0.7901234568}, {"xi": 0.0, "eta": 0.7745966692, "w": 0.4938271605}, {"xi": 0.7745966692,
    "eta": -0.7745966692, "w": 0.3086419753}, {"xi": 0.7745966692, "eta": 0.0, "w": 0.4938271605},
    {"xi": 0.7745966692, "eta": 0.7745966692, "w": 0.3086419753}], "surfaceZ": 0.0},
    "wakeSegs": "$wake", "waveParams": {"_1": {"x": 4.0, "y": 1000.0, "z": 9.81},
    "_2": {"trWeight": 0.0, "hollowLen": 0.0, "ySym": false}}, "sigmaWeights": "$sw"}},
    "expect": {"outputs.out": {"approx": 0.052516, "rel": 0.002}, "faultBits": 0}},
  {"note": "Gradient buffer with the same 16-per-panel layout as quadsWithMeta.",
    "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 16}, "save": {"gQm": "id"}},
  {"note": "All gradients in one call. d(R)/d(rho) = R / rho; d(R)/d(surfaceZ) is the heave derivative.",
    "tool": "run_grad", "arguments": {"bundle": "kochin_ad", "kernel": "kochinMeshRw",
    "inputs": {"quadsWithMeta": "$qm", "glCtx": {"grid": [{"xi": -0.7745966692, "eta": -0.7745966692,
    "w": 0.3086419753}, {"xi": -0.7745966692, "eta": 0.0, "w": 0.4938271605}, {"xi": -0.7745966692,
    "eta": 0.7745966692, "w": 0.3086419753}, {"xi": 0.0, "eta": -0.7745966692, "w": 0.4938271605},
    {"xi": 0.0, "eta": 0.0, "w": 0.7901234568}, {"xi": 0.0, "eta": 0.7745966692, "w": 0.4938271605},
    {"xi": 0.7745966692, "eta": -0.7745966692, "w": 0.3086419753}, {"xi": 0.7745966692, "eta": 0.0,
    "w": 0.4938271605}, {"xi": 0.7745966692, "eta": 0.7745966692, "w": 0.3086419753}],
    "surfaceZ": 0.0}, "wakeSegs": "$wake", "waveParams": {"_1": {"x": 4.0, "y": 1000.0, "z": 9.81},
    "_2": {"trWeight": 0.0, "hollowLen": 0.0, "ySym": false}}, "sigmaWeights": "$sw"},
    "grad_out": {"out_quadsWithMeta": "$gQm"}}, "expect": {"primalOutputs.out_0": {"approx": 0.052516,
    "rel": 0.002}, "gradOutputs.out_waveParams._1.y": {"approx": 5.2516e-05, "rel": 0.002},
    "gradOutputs.out_glCtx.surfaceZ": {"approx": -0.097193, "rel": 0.002}}},
  {"note": "d(R)/d(z) of a lower corner and an upper corner in N/m, then d(R)/d(sNx) = 2 R / sNx.",
    "tool": "read_buffer", "arguments": {"id": "$gQm"}, "expect": {"values.0": {"approx": 0.0,
    "abs": 1e-09}, "values.2": {"approx": -0.50086, "rel": 0.005}, "values.5": {"approx": 0.54946,
    "rel": 0.005}, "values.12": {"approx": -0.026258, "rel": 0.002}}},
  {"note": "The same gradient in three stages. Stage 0: body panels (also usable by the kochin bundle).",
    "tool": "run_kernel", "arguments": {"bundle": "kochin_ad", "kernel": "ad0_prep_panels",
    "inputs": {"quadsWithMeta": "$qm", "glCtx": {"grid": [{"xi": -0.7745966692, "eta": -0.7745966692,
    "w": 0.3086419753}, {"xi": -0.7745966692, "eta": 0.0, "w": 0.4938271605}, {"xi": -0.7745966692,
    "eta": 0.7745966692, "w": 0.3086419753}, {"xi": 0.0, "eta": -0.7745966692, "w": 0.4938271605},
    {"xi": 0.0, "eta": 0.0, "w": 0.7901234568}, {"xi": 0.0, "eta": 0.7745966692, "w": 0.4938271605},
    {"xi": 0.7745966692, "eta": -0.7745966692, "w": 0.3086419753}, {"xi": 0.7745966692, "eta": 0.0,
    "w": 0.4938271605}, {"xi": 0.7745966692, "eta": 0.7745966692, "w": 0.3086419753}],
    "surfaceZ": 0.0}}}, "save": {"panels": "outputs.out"}},
  {"note": "Stage 1 returns structs: 10 f64 per mode in a flat buffer.", "tool": "alloc_buffer",
    "arguments": {"dtype": "f64", "length": 160}, "save": {"modes": "id"}},
  {"tool": "run_kernel", "arguments": {"bundle": "kochin_ad", "kernel": "ad1_mode_adjoints",
    "inputs": {"bodyPanels": "$panels", "wakeSegs": "$wake", "waveParams": {"_1": {"x": 4.0,
    "y": 1000.0, "z": 9.81}, "_2": {"trWeight": 0.0, "hollowLen": 0.0, "ySym": false}},
    "sigmaWeights": "$sw"}, "out": {"out": "$modes"}}},
  {"note": "Mode 0: its share of R, then kx, ky, kappa, the transom transfer (2), and d(share)/d(B+, B-) (4).",
    "tool": "read_buffer", "arguments": {"id": "$modes", "count": 10},
    "expect": {"values.0": {"approx": 0.013311, "rel": 0.001}, "values.1": {"approx": 0.617504,
    "rel": 1e-06}, "values.3": {"approx": 0.6219141, "rel": 1e-06}, "values.6": {"approx": 0.61976,
    "rel": 0.001}}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 12}, "save": {"gQuads": "id"}},
  {"note": "Stage 2: 12 f64 per panel, the corner gradients only.", "tool": "run_kernel",
    "arguments": {"bundle": "kochin_ad", "kernel": "ad2_mesh_vertex_grad",
    "inputs": {"quadsWithMeta": "$qm", "glCtx": {"grid": [{"xi": -0.7745966692, "eta": -0.7745966692,
    "w": 0.3086419753}, {"xi": -0.7745966692, "eta": 0.0, "w": 0.4938271605}, {"xi": -0.7745966692,
    "eta": 0.7745966692, "w": 0.3086419753}, {"xi": 0.0, "eta": -0.7745966692, "w": 0.4938271605},
    {"xi": 0.0, "eta": 0.0, "w": 0.7901234568}, {"xi": 0.0, "eta": 0.7745966692, "w": 0.4938271605},
    {"xi": 0.7745966692, "eta": -0.7745966692, "w": 0.3086419753}, {"xi": 0.7745966692, "eta": 0.0,
    "w": 0.4938271605}, {"xi": 0.7745966692, "eta": 0.7745966692, "w": 0.3086419753}],
    "surfaceZ": 0.0}, "modeAdjoints": "$modes"}, "out": {"out": "$gQuads"}}},
  {"note": "Same corner gradients as run_grad.", "tool": "read_buffer", "arguments": {"id": "$gQuads"},
    "expect": {"values.2": {"approx": -0.50086, "rel": 0.005}, "values.5": {"approx": 0.54946,
    "rel": 0.005}}}
]
```

## Viewing results

- Which waves carry the resistance: read the `ad1` output and plot every tenth value against the
  nodes, `open_view_plot(series=[{name: 'share of R_W', x: <sigma nodes>, y: <shares>}], x_label='sigma', y_label='N')`.
- Optimisation history: `open_view_plot` with one point per iteration (resistance, and displaced
  volume to confirm it is held).
- Wave pattern before and after: `k5_kelvin_wake` in `kochin`, shown with `open_view_field`.
- This bundle has no geometry to view.

## Pitfalls

- **Stepping the mesh buffer directly.** `out_quadsWithMeta` contains derivatives with respect to
  `sNx`, `sC` and `muEff` as well as the corners. Passing it to `step_optimizer` on the
  `quadsWithMeta` buffer would change the source rule (lowering `|sNx|` lowers resistance without
  changing the hull) and move every panel's corners independently, tearing the mesh apart. Combine
  the corner gradients onto shared design variables yourself.
- **No constraint is built in.** The smallest wave resistance is no hull. Hold displacement (and any
  other requirement) fixed in your update.
- **`kochinCoeffsRw` corner gradients are at fixed strengths.** They leave out the change of source
  strength with shape. In the worked example the upper-corner `z` gradient is 0.550 from
  `kochinMeshRw` and 0.025 from `kochinCoeffsRw`. For thin-ship shape optimisation use
  `kochinMeshRw` or the three stages.
- **Speed derivative.** `out_waveParams._1.x` is taken with the meta held fixed. With thin-ship
  meta `sNx = -U`, the full derivative with respect to speed is that value minus the sum over
  panels of the `sNx` derivative.
- **Too few modes, or too short a range.** Resistance and gradient are silently wrong. A hull that
  pierces the surface needs `sigma` out to about 7 or more and on the order of 100 or more nodes
  (a 10 m Wigley hull at 3.5 m/s loses 1.1% of its resistance with nodes only up to `sigma = 4`);
  the 16 nodes of the worked example are enough only because its panel is deep.
- **`ySym = true` with a full hull** counts every panel twice and returns four times the
  resistance.
- **Panels above the waterline are not ignored.** They are moved onto the surface and radiate
  strongly. Panel only the wetted surface, and set `surfaceZ` to its waterline.
- **A sample exactly on the surface.** The clamp at `surfaceZ` has a kink: for a panel whose
  quadrature samples lie exactly at `surfaceZ` (for example a panel centred on the waterline) the
  `z` gradient is one-sided and does not match a centred finite difference.
- **Struct outputs cannot be read.** `ad0_prep_panels`, `ad1_mode_adjoints` and
  `ad2_mesh_vertex_grad` return struct buffers that `read_buffer` rejects, and so do the gradient
  buffers of `run_grad`. Pass your own flat `f64` buffers (`41 * P`, `10 * M`, `12 * P`,
  `16 * P`) through `out` or `grad_out`. The auto-allocated buffers can still be passed on to the
  next kernel.
