---
title: Panel Influence Coefficients with Free-Surface Images
category: Hydrodynamics & Potential Flow
summary: Source and doublet potential coefficients of flat quad panels and trailing wake strips, with y-symmetry and speed-weighted free-surface mirror images, and their derivatives. Building blocks of a panel method; no solver.
---

# Panel Influence Coefficients with Free-Surface Images (`froude`)

Gives the velocity potential that one flat quadrilateral panel carrying a unit source strength or
a unit doublet strength induces at a point, and the same for a trailing wake strip. These numbers
are the entries of the influence matrices of a constant-strength panel method (a boundary-element
method) for the flow around hulls and foils. The free surface is not solved for. It is replaced by
mirror images of the panels above the water, multiplied by a weight between +1 and -1 that depends
on speed; `f1_froude_weights` computes that weight from a Froude number, hence the bundle name.
Every coefficient also comes with its derivatives with respect to the point and the panel geometry.

This bundle does not solve for a flow. It has no linear solver and returns no forces, waves or
meshes. Use it to build or check influence coefficients, to evaluate the potential of strengths you
already have, or to differentiate coefficients with respect to geometry. For wave resistance, free
surface waves, or lifting foils use the `hullwave` bundles (`hullwave`, `hullwave_steady`,
`hullwave_grad`, `hullwave_grad_2dof`, `hullwave_grad_foiling`).
Everything here is `f32`, so expect about seven significant digits.

## Conventions

- **Axes and units.** `z` is up. The free surface is the plane `z = surfaceZ` and the symmetry plane
  is `y = 0`. Downstream is `+x`; only the wake strips use that. Any consistent length unit works
  (metres if `g = 9.81`).
- **What `B` and `C` are.** For a panel with unit normal `n`, a field point `P` and points `Q` on
  the panel at distance `r` from `P`: `B = -(1/(4*pi)) * integral of dS / r` and
  `C = (1/(4*pi)) * integral of (P - Q).n / r^3 dS`. A panel with source strength `sigma` and
  doublet strength `mu` contributes `B * sigma + C * mu` to the potential. `B` has units of length
  and is always negative. `C` has no units: it is the solid angle the panel covers as seen from the
  point, divided by `4*pi`, positive on the side the normal points to and negative on the other. It
  jumps by 1 across the panel. Results are a `Complex`: `re = B`, `im = C`.
- **Panel geometry (`PanelGeom`, 20 `f32`).** `quad.p0`, `p1`, `p2`, `p3` (3 each), then
  `surf.cent` (3), `surf.norm` (3), `surf.areaDiag.re` = area and `surf.areaDiag.im` = diag. No
  kernel derives the last eight numbers from the corners; you compute them: `cent` is the mean of
  the corners, `norm` is `(p2 - p0) x (p3 - p1)` scaled to unit length, area is half the length of
  that cross product, and diag is the longer of `|p2 - p0|` and `|p3 - p1|`. List the corners
  counter-clockwise as seen from the side the normal points to. A non-planar quad is evaluated as
  the two triangles `(p0, p1, p2)` and `(p0, p2, p3)`. For a triangle, repeat the last corner
  (`p3 = p2`) and give the triangle's own centroid, area and longest edge.
- **Near and far.** Within 4.5 diag of the centroid the kernels integrate over the panel exactly,
  using only the corners. Beyond 6.5 diag they replace the panel by a point source and a point
  dipole at `cent` (`B = -area / (4*pi*r)`, `C = area * (P - cent).norm / (4*pi*r^3)`), using only
  `cent`, `norm` and area. In between they blend the two. For a unit square at 7 diag on its axis
  the point form is 0.08% off in `B` and 0.25% off in `C`.
- **Self term.** At a panel's own centroid the doublet coefficient is defined as `-0.5`, the limit
  of `C` when the point comes to the panel from the side its normal points away from. For a closed
  body with normals pointing out into the water, that is the limit from inside the body. `B` at the
  centroid is the exact in-plane integral. You ask for the self term explicitly: `active = false`
  in `f7`/`f8`, `actPrimary = false` in `f2`/`f5`, `selfId` in `f4`. `bodyDual3` finds it by
  position instead.
- **Wake strip (`WakeStrip`, 13 `f32`).** `quad.p0..p3` (12), then `chord`. A sheet of unit doublet
  strength that starts at a trailing edge and runs downstream. The trailing edge must be the edge
  from `p0` to `p1` or from `p0` to `p3`; the kernel picks whichever of the two spans less `x`. The
  coefficient is positive on the side `(p2 - p0) x (p3 - p1)` points to and tends to +0.5 and -0.5
  on the two faces of the sheet. Up to 0.8 `chord` downstream of the trailing-edge midpoint the
  kernel evaluates the quad as given. Beyond 2.6 `chord` it evaluates a sheet that starts at the
  trailing edge and runs to infinity along `+x`, smoothed over a core radius of 0.1 `chord`, and
  the two downstream corners no longer matter. In between it blends. `chord` is only this reference
  length; 0 means "use the trailing-edge span", and the minimum is 0.01.
- **Images (`flags`).** `ySym = true` adds the mirror image of the panel in `y = 0`: give half of a
  symmetric body. `hasZ = true` adds the mirror image in the free surface, multiplied by `imgW`;
  with both flags there is a fourth image, mirrored in both planes and also multiplied by `imgW`.
  Set `twoSurfZ = 2 * surfaceZ`. The images are true mirror images, normals included. `imgW = +1`
  makes the free surface a rigid lid (no flow through it), `imgW = -1` makes the potential zero on
  it, and values in between blend the two. The self term applies to the panel itself, never to its
  images. `imgW` is a field next to the geometry (`wpan = {geom, imgW}`, `wwake = {strip, imgW}`),
  so each panel can have its own.
- **Image weights (`f1_froude_weights`).** `w = (1 - Fr^2) / (1 + Fr^2)`: +1 at rest, 0 at
  `Fr^2 = 1`, toward -1 at high speed. For the hull `Fr^2 = 2*pi*U^2 / (g*L)` with `L` the hull
  length, so the weight crosses zero at `U = sqrt(g*L / (2*pi))`. For each submerged component
  (a foil or strut) `Fr^2 = U^2 / (g*h)`, with `h` the area-weighted mean depth of its panels below
  the surface. `cfg` is `[[U, g], [L, surfaceZ]]`. `comps` holds 2 `f32` per component:
  the sum of its panel areas, then the sum of area times centroid `z`. `L` and `h` have a smooth
  floor at 0.05. `out_0` is the hull weight and `out_1` a readable `f32` buffer with one weight per
  component. The intended use is `out_0` as `imgW` of the hull panels and `out_1` as `imgW` of each
  component's panels and wake strips.
- **Value inputs** are JSON objects: `pt` is `{"x", "y", "z"}`, and `geom`, `strip`, `wpan`,
  `wwake`, `flags` and `row` are nested objects with the field names above (see the example).
- **Buffers are written flat by you.** No kernel in any bundle produces them. The counts `N`, `W`,
  `M` and `C` are inferred from the buffer lengths.
  - `f4_morino_row_pot` `body` (`MorinoBodyCol`): 24 four-byte slots per panel. Slot 0 is `panelId`,
    a 32-bit integer; slots 1 to 20 are the `PanelGeom`; slot 21 is `imgW`; slot 22 is `sigma`;
    slot 23 is `mu`.
  - `f4_morino_row_pot` `wakes` (`MorinoWakeCol`): 15 `f32` per strip: the `WakeStrip` (13), `imgW`,
    then its doublet strength `gamma`. With no wake pass one all-zero strip.
  - `bodyDual3` and `wakeDual3` `pts`: 9 `f32` per point: position, tangent `d0`, tangent `d1`.
  - `bodyDual3` `panels`: 60 `f32` per panel: the `PanelGeom`, its tangent `d0` (20), its tangent
    `d1` (20). `wakeDual3` `wakes`: 39 `f32` per strip: the `WakeStrip`, `d0` (13), `d1` (13).
- **The integer in `body`.** A Lam Studio buffer has one dtype, and `body` mixes one integer with 23
  floats. Either allocate `f32` and write the id as a float, in which case the kernel sees the bit
  pattern of that float and `selfId` must be that bit pattern (`1.0` is 1065353216, `2.0` is
  1073741824, `3.0` is 1077936128; for a whole number `n` with `e = floor(log2(n))` it is
  `8388608 * (126 + e + n / 2^e)`). Or allocate `i32` and write every float as its IEEE-754
  single-precision bit pattern, in which case ids are plain integers. `selfId = -1` matches no
  panel in either scheme as long as no id slot holds it.
- **Tangents.** A tangent is the derivative of every input number with respect to one design
  parameter. `bodyDual3` and `wakeDual3` carry two of them, `d0` and `d1`, through each coefficient.
  Output of `bodyDual3`: 6 `f32` per entry, `(B, dB/d0, dB/d1, C, dC/d0, dC/d1)`, entry index
  `i * N + j` for point `i` and panel `j`. Output of `wakeDual3`: 3 `f32` per entry,
  `(C, dC/d0, dC/d1)`, index `i * W + j`. These two kernels evaluate the panel itself only, without
  images.
- **Jacobian results** are nested pairs. `f8_quad_1img_jac` returns `{"_1": value, "_2": grads}`
  with `value = {re: B, im: C}` and
  `grads = {"_1": {"_1": dB/dpt, "_2": dB/dgeom}, "_2": {"_1": dC/dpt, "_2": dC/dgeom}}`,
  where each gradient has the shape of the input it belongs to. `f5` is the same with
  `{geom, imgW}` in place of `geom`. `f9_wake_1img_jac` returns
  `{"_1": C, "_2": {"_1": dC/dpt, "_2": dC/dstrip}}`, and `f6` the same with `{strip, imgW}`. The
  20 numbers of a panel are treated as independent: the near field has derivatives with respect to
  the corners only, the far field with respect to `cent`, `norm` and area only.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `f7_quad_1img` | one panel, `@grad` | `(B, C)` of one panel at one point, no images. `active = false` gives the self term. |
| `f8_quad_1img_jac` | one panel, derivatives | `f7` plus the gradients of `B` and of `C` with respect to `pt` and `geom`, in one call. |
| `f2_katz_plotkin_4img` | one panel with images | `(B, C)` of a panel plus its `y = 0` and free-surface images, as selected by `flags`. `actPrimary = false` gives the self term. |
| `f5_katz_plotkin_4img_jac` | one panel with images, derivatives | `f2` plus the gradients of `B` and of `C` with respect to `pt`, `geom` and `imgW`. |
| `f10_wake_1img` | one wake strip, `@grad` | Doublet coefficient of one wake strip at one point, no images. |
| `f9_wake_1img_jac` | one wake strip, derivatives | `f10` plus its gradient with respect to `pt` and `strip`. |
| `f3_wake_doublet_4img` | wake strip with images | Doublet coefficient of a wake strip plus its images. |
| `f6_wake_doublet_4img_jac` | wake strip with images, derivatives | `f3` plus its gradient with respect to `pt`, `strip` and `imgW`. |
| `f1_froude_weights` | image weights | Free-surface image weight for the hull (`out_0`) and for each submerged component (`out_1`) from speed, gravity, hull length and component depth. |
| `f4_morino_row_pot` | potential at a point | Potential at `row.pt` of `N` panels with strengths `(sigma, mu)` and `W` wake strips with strengths `gamma`, images included: the sum of `B * sigma + C * mu` over panels plus `C * gamma` over strips. The panel whose `panelId` equals `row.selfId` gets the self term. |
| `bodyDual3` | matrix with tangents | `(B, C)` of every panel at every point, with two tangents, as an `M` by `N` matrix. No images. A point within 0.01 diag of a panel's centroid gets the self term. |
| `wakeDual3` | matrix with tangents | Doublet coefficient of every wake strip at every point, with two tangents, as an `M` by `W` matrix. No images. |

## Pipeline

1. Describe each panel as a `PanelGeom`: four corners, then centroid, unit normal, area and diag
   computed from them. Describe each wake strip as four corners and a chord.
2. With a free surface, choose the image weights: +1 or -1 for the two limits, or
   `f1_froude_weights` for the speed-dependent blend.
3. Get coefficients. For single values call `f2_katz_plotkin_4img` and `f3_wake_doublet_4img`
   (or `f7_quad_1img` and `f10_wake_1img` without images); several calls go into one `run_batch`.
   For a whole matrix of points against panels call `bodyDual3` and `wakeDual3`. They have no
   images, so add the mirrored points `(x, -y, z)`, `(x, y, 2*surfaceZ - z)` and
   `(x, -y, 2*surfaceZ - z)` as extra rows and combine: row of the point, plus row of the
   `y`-mirrored point, plus `imgW` times the rows of the two `z`-mirrored points. A mirrored point's
   tangents have the mirrored component negated.
4. Solve for the strengths outside this bundle. It has no linear solver.
5. With strengths known, `f4_morino_row_pot` gives the potential at any point, one point per call.
6. For derivatives use the `_jac` kernels (value and all gradients in one call), `run_grad` on
   `f7_quad_1img` or `f10_wake_1img`, or tangents through `bodyDual3` and `wakeDual3`. `f7` returns
   two numbers, so `run_grad` needs `cotangents: {"dOut": {"re": 1, "im": 0}}` for the gradient of
   `B`, or `{"re": 0, "im": 1}` for the gradient of `C`.

## Worked example

One unit square panel 1 below the free surface `z = 0`, facing up. It is also the top face of a unit
cube centred on `(0, 0, -1.5)`, used later. Every expected value has a closed form:

- From a point 0.5 above its centre, the square is one face of a cube seen from the cube's centre,
  so it covers a sixth of all directions: `C = 1/6`. The source integral for a square gives
  `B = -0.126267` there. At its own centroid `C = -0.5` and `B = -asinh(1)/pi = -0.280550`.
- At `(6, 0, -9)` the panel is 10 away, more than 6.5 diag, and is a point source and dipole:
  `B = -1/(40*pi) = -0.00795775` and `C = 1 * (-8) / (4*pi*1000) = -0.000636620`.
- The derivative of a source potential along the normal is the doublet potential, so
  `dB/d(pt.z) = C = 1/6`. On the axis `C = asin(1 / (1 + 4*h^2)) / pi` at height `h`, so
  `dC/d(pt.z) = -1 / (pi * sqrt(0.75)) = -0.367553` at `h = 0.5`.
- At 2 m/s with `g = 9.81`, a 10 m hull has `Fr^2 = 2*pi*4 / 98.1 = 0.2562` and weight 0.592109.
  A component 1 m deep has `Fr^2 = 4 / 9.81 = 0.4077` and weight 0.420710.
- A point on the free surface is as far from the panel as from its image. With `imgW = +1` the
  result is twice the single-panel value at distance 1 (`B = 2 * -0.0738955`,
  `C = 2 * asin(0.2)/pi = 2 * 0.0640942`) and its vertical derivative is zero. With `imgW = -1` it
  is exactly zero.
- The wake strip starts at `x = 0.5` and runs to `x = 20.5` at `z = -1`, normal up. The potential
  jumps by the strength across it: +0.5 just above and -0.5 just below (0.4993 at 1 mm from a
  sheet 1 wide). The four-image value is the value at the point plus `imgW` times the value at the
  mirrored point: `0.499337 + 0.42071 * 0.077006 = 0.531734`.
- A closed body with unit doublets on every face and normals pointing outward gives potential -1
  at every point inside (the faces cover all directions, each seen from its negative side) and 0
  at every point outside. At a face centroid, with that face as the self panel, it is
  `-0.5 - 0.5 = -1`. The image adds nothing, because the mirrored point is outside the cube. With
  the wake strip at strength 0.3 added, a point outside the cube and just above the sheet sees
  `0.3 * 0.531734 = 0.15952`.

The `body` buffer is written as `f32` with ids `1.0` to `6.0`, so the top face is
`selfId = 1065353216`. The last steps repeat the first values through `bodyDual3` for two points
against the top face. Tangent `d0` moves the first point up, so `dB/d0 = C` and
`dC/d0 = -0.367553`. Tangent `d1` moves both points and the panel up together, so every `d1`
derivative is zero.

```json lamp-example
[
  {"note": "Point 0.5 above the panel centre: source B and doublet C per unit strength. C is 1/6.",
    "tool": "run_kernel", "arguments": {"bundle": "froude", "kernel": "f7_quad_1img",
    "inputs": {"pt": {"x": 0, "y": 0, "z": -0.5}, "geom": {"quad": {"p0": {"x": -0.5, "y": -0.5,
    "z": -1}, "p1": {"x": 0.5, "y": -0.5, "z": -1}, "p2": {"x": 0.5, "y": 0.5, "z": -1},
    "p3": {"x": -0.5, "y": 0.5, "z": -1}}, "surf": {"cent": {"x": 0, "y": 0, "z": -1}, "norm": {"x": 0,
    "y": 0, "z": 1}, "areaDiag": {"re": 1, "im": 1.4142135}}}, "active": true}},
    "expect": {"outputs.out.re": {"approx": -0.126267, "rel": 0.0001},
    "outputs.out.im": {"approx": 0.1666667, "rel": 0.0001}, "faultBits": 0}},
  {"note": "The panel's own centroid, active = false: the self term.", "tool": "run_kernel",
    "arguments": {"bundle": "froude", "kernel": "f7_quad_1img", "inputs": {"pt": {"x": 0, "y": 0,
    "z": -1}, "geom": {"quad": {"p0": {"x": -0.5, "y": -0.5, "z": -1}, "p1": {"x": 0.5, "y": -0.5,
    "z": -1}, "p2": {"x": 0.5, "y": 0.5, "z": -1}, "p3": {"x": -0.5, "y": 0.5, "z": -1}},
    "surf": {"cent": {"x": 0, "y": 0, "z": -1}, "norm": {"x": 0, "y": 0, "z": 1}, "areaDiag": {"re": 1,
    "im": 1.4142135}}}, "active": false}}, "expect": {"outputs.out.re": {"approx": -0.28055,
    "rel": 0.0001}, "outputs.out.im": -0.5}},
  {"note": "10 away (more than 6.5 diagonals): point source and point dipole.", "tool": "run_kernel",
    "arguments": {"bundle": "froude", "kernel": "f7_quad_1img", "inputs": {"pt": {"x": 6, "y": 0,
    "z": -9}, "geom": {"quad": {"p0": {"x": -0.5, "y": -0.5, "z": -1}, "p1": {"x": 0.5, "y": -0.5,
    "z": -1}, "p2": {"x": 0.5, "y": 0.5, "z": -1}, "p3": {"x": -0.5, "y": 0.5, "z": -1}},
    "surf": {"cent": {"x": 0, "y": 0, "z": -1}, "norm": {"x": 0, "y": 0, "z": 1}, "areaDiag": {"re": 1,
    "im": 1.4142135}}}, "active": true}}, "expect": {"outputs.out.re": {"approx": -0.00795775,
    "rel": 0.0001}, "outputs.out.im": {"approx": -0.00063662, "rel": 0.0001}}},
  {"note": "Gradient of B alone: cotangent (re, im) = (1, 0). d(B)/d(pt.z) equals C.",
    "tool": "run_grad", "arguments": {"bundle": "froude", "kernel": "f7_quad_1img",
    "inputs": {"pt": {"x": 0, "y": 0, "z": -0.5}, "geom": {"quad": {"p0": {"x": -0.5, "y": -0.5,
    "z": -1}, "p1": {"x": 0.5, "y": -0.5, "z": -1}, "p2": {"x": 0.5, "y": 0.5, "z": -1},
    "p3": {"x": -0.5, "y": 0.5, "z": -1}}, "surf": {"cent": {"x": 0, "y": 0, "z": -1}, "norm": {"x": 0,
    "y": 0, "z": 1}, "areaDiag": {"re": 1, "im": 1.4142135}}}, "active": true},
    "cotangents": {"dOut": {"re": 1, "im": 0}}},
    "expect": {"gradOutputs.out.pt.z": {"approx": 0.1666667, "rel": 0.0001}}},
  {"note": "Value and both gradients: _2._1 is d(B), _2._2 is d(C); each is (d/d pt, d/d geom).",
    "tool": "run_kernel", "arguments": {"bundle": "froude", "kernel": "f8_quad_1img_jac",
    "inputs": {"pt": {"x": 0, "y": 0, "z": -0.5}, "geom": {"quad": {"p0": {"x": -0.5, "y": -0.5,
    "z": -1}, "p1": {"x": 0.5, "y": -0.5, "z": -1}, "p2": {"x": 0.5, "y": 0.5, "z": -1},
    "p3": {"x": -0.5, "y": 0.5, "z": -1}}, "surf": {"cent": {"x": 0, "y": 0, "z": -1}, "norm": {"x": 0,
    "y": 0, "z": 1}, "areaDiag": {"re": 1, "im": 1.4142135}}}, "active": true}},
    "expect": {"outputs.out._1.im": {"approx": 0.1666667, "rel": 0.0001},
    "outputs.out._2._1._1.z": {"approx": 0.1666667, "rel": 0.0001},
    "outputs.out._2._2._1.z": {"approx": -0.367553, "rel": 0.0001}}},
  {"note": "One submerged component as (sum of area, sum of area * z): 1 m^2 at z = -1.",
    "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 2}, "save": {"comps": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$comps", "values": [1, -1]}},
  {"note": "cfg = ((speed, g), (hull length, surfaceZ)). out_0 is the hull weight.",
    "tool": "run_kernel", "arguments": {"bundle": "froude", "kernel": "f1_froude_weights",
    "inputs": {"cfg": [[2, 9.81], [10, 0]], "comps": "$comps"}}, "save": {"wComps": "outputs.out_1"},
    "expect": {"outputs.out_0": {"approx": 0.592109, "rel": 0.0001}, "faultBits": 0}},
  {"note": "Weight of the component 1 m deep. Used below as imgW = 0.42071.", "tool": "read_buffer",
    "arguments": {"id": "$wComps"}, "expect": {"values.0": {"approx": 0.42071, "rel": 0.0001}}},
  {"note": "On the free surface with imgW = +1 (rigid lid): twice the single-panel values.",
    "tool": "run_kernel", "arguments": {"bundle": "froude", "kernel": "f2_katz_plotkin_4img",
    "inputs": {"pt": {"x": 0, "y": 0, "z": 0}, "wpan": {"geom": {"quad": {"p0": {"x": -0.5, "y": -0.5,
    "z": -1}, "p1": {"x": 0.5, "y": -0.5, "z": -1}, "p2": {"x": 0.5, "y": 0.5, "z": -1},
    "p3": {"x": -0.5, "y": 0.5, "z": -1}}, "surf": {"cent": {"x": 0, "y": 0, "z": -1}, "norm": {"x": 0,
    "y": 0, "z": 1}, "areaDiag": {"re": 1, "im": 1.4142135}}}, "imgW": 1},
    "flags": {"actPrimary": true, "ySym": false, "hasZ": true, "twoSurfZ": 0}}},
    "expect": {"outputs.out.re": {"approx": -0.147791, "rel": 0.0001},
    "outputs.out.im": {"approx": 0.128188, "rel": 0.0001}}},
  {"note": "imgW = -1: the potential vanishes on the free surface.", "tool": "run_kernel",
    "arguments": {"bundle": "froude", "kernel": "f2_katz_plotkin_4img", "inputs": {"pt": {"x": 0,
    "y": 0, "z": 0}, "wpan": {"geom": {"quad": {"p0": {"x": -0.5, "y": -0.5, "z": -1}, "p1": {"x": 0.5,
    "y": -0.5, "z": -1}, "p2": {"x": 0.5, "y": 0.5, "z": -1}, "p3": {"x": -0.5, "y": 0.5, "z": -1}},
    "surf": {"cent": {"x": 0, "y": 0, "z": -1}, "norm": {"x": 0, "y": 0, "z": 1}, "areaDiag": {"re": 1,
    "im": 1.4142135}}}, "imgW": -1}, "flags": {"actPrimary": true, "ySym": false, "hasZ": true,
    "twoSurfZ": 0}}}, "expect": {"outputs.out.re": {"approx": 0, "abs": 1e-07},
    "outputs.out.im": {"approx": 0, "abs": 1e-07}}},
  {"note": "imgW = +1: no vertical derivative of B or C at the surface (no flow through the lid).",
    "tool": "run_kernel", "arguments": {"bundle": "froude", "kernel": "f5_katz_plotkin_4img_jac",
    "inputs": {"pt": {"x": 0.2, "y": 0.1, "z": 0}, "wpan": {"geom": {"quad": {"p0": {"x": -0.5,
    "y": -0.5, "z": -1}, "p1": {"x": 0.5, "y": -0.5, "z": -1}, "p2": {"x": 0.5, "y": 0.5, "z": -1},
    "p3": {"x": -0.5, "y": 0.5, "z": -1}}, "surf": {"cent": {"x": 0, "y": 0, "z": -1}, "norm": {"x": 0,
    "y": 0, "z": 1}, "areaDiag": {"re": 1, "im": 1.4142135}}}, "imgW": 1},
    "flags": {"actPrimary": true, "ySym": false, "hasZ": true, "twoSurfZ": 0}}},
    "expect": {"outputs.out._2._1._1.z": {"approx": 0, "abs": 1e-06},
    "outputs.out._2._2._1.z": {"approx": 0, "abs": 1e-06}}},
  {"note": "1 mm above the wake sheet, far downstream of its trailing edge: half the unit jump.",
    "tool": "run_kernel", "arguments": {"bundle": "froude", "kernel": "f10_wake_1img",
    "inputs": {"pt": {"x": 10, "y": 0, "z": -0.999}, "strip": {"quad": {"p0": {"x": 0.5, "y": -0.5,
    "z": -1}, "p1": {"x": 20.5, "y": -0.5, "z": -1}, "p2": {"x": 20.5, "y": 0.5, "z": -1},
    "p3": {"x": 0.5, "y": 0.5, "z": -1}}, "chord": 1}}}, "expect": {"outputs.out": {"approx": 0.5,
    "abs": 0.001}}},
  {"note": "1 mm below: the other half.", "tool": "run_kernel", "arguments": {"bundle": "froude",
    "kernel": "f10_wake_1img", "inputs": {"pt": {"x": 10, "y": 0, "z": -1.001},
    "strip": {"quad": {"p0": {"x": 0.5, "y": -0.5, "z": -1}, "p1": {"x": 20.5, "y": -0.5, "z": -1},
    "p2": {"x": 20.5, "y": 0.5, "z": -1}, "p3": {"x": 0.5, "y": 0.5, "z": -1}}, "chord": 1}}},
    "expect": {"outputs.out": {"approx": -0.5, "abs": 0.001}}},
  {"note": "The first point mirrored in the free surface.", "tool": "run_kernel",
    "arguments": {"bundle": "froude", "kernel": "f10_wake_1img", "inputs": {"pt": {"x": 10, "y": 0,
    "z": 0.999}, "strip": {"quad": {"p0": {"x": 0.5, "y": -0.5, "z": -1}, "p1": {"x": 20.5, "y": -0.5,
    "z": -1}, "p2": {"x": 20.5, "y": 0.5, "z": -1}, "p3": {"x": 0.5, "y": 0.5, "z": -1}},
    "chord": 1}}}, "expect": {"outputs.out": {"approx": 0.077006, "rel": 0.0001}}},
  {"note": "Four-image form: primary value plus imgW times the value at the mirrored point.",
    "tool": "run_kernel", "arguments": {"bundle": "froude", "kernel": "f3_wake_doublet_4img",
    "inputs": {"pt": {"x": 10, "y": 0, "z": -0.999}, "wwake": {"strip": {"quad": {"p0": {"x": 0.5,
    "y": -0.5, "z": -1}, "p1": {"x": 20.5, "y": -0.5, "z": -1}, "p2": {"x": 20.5, "y": 0.5, "z": -1},
    "p3": {"x": 0.5, "y": 0.5, "z": -1}}, "chord": 1}, "imgW": 0.42071}, "flags": {"ySym": false,
    "hasZ": true, "twoSurfZ": 0}}}, "expect": {"outputs.out": {"approx": 0.531734, "rel": 0.0001}}},
  {"note": "Cube faces, 24 f32 each: id, 4 corners, cent, norm, area, diag, imgW, sigma, mu.",
    "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 144}, "save": {"body": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$body", "values": [1, -0.5, -0.5, -1, 0.5, -0.5, -1,
    0.5, 0.5, -1, -0.5, 0.5, -1, 0, 0, -1, 0, 0, 1, 1, 1.4142135, 0.42071, 0, 1, 2, -0.5, -0.5, -2,
    -0.5, 0.5, -2, 0.5, 0.5, -2, 0.5, -0.5, -2, 0, 0, -2, 0, 0, -1, 1, 1.4142135, 0.42071, 0, 1, 3,
    0.5, -0.5, -2, 0.5, 0.5, -2, 0.5, 0.5, -1, 0.5, -0.5, -1, 0.5, 0, -1.5, 1, 0, 0, 1, 1.4142135,
    0.42071, 0, 1, 4, -0.5, -0.5, -2, -0.5, -0.5, -1, -0.5, 0.5, -1, -0.5, 0.5, -2, -0.5, 0, -1.5, -1,
    0, 0, 1, 1.4142135, 0.42071, 0, 1, 5, -0.5, 0.5, -2, -0.5, 0.5, -1, 0.5, 0.5, -1, 0.5, 0.5, -2, 0,
    0.5, -1.5, 0, 1, 0, 1, 1.4142135, 0.42071, 0, 1, 6, -0.5, -0.5, -2, 0.5, -0.5, -2, 0.5, -0.5, -1,
    -0.5, -0.5, -1, 0, -0.5, -1.5, 0, -1, 0, 1, 1.4142135, 0.42071, 0, 1]}},
  {"note": "One all-zero wake strip (15 f32): no wake yet.", "tool": "alloc_buffer",
    "arguments": {"dtype": "f32", "length": 15}, "save": {"wakes": "id"}},
  {"note": "Unit doublets on a closed body: potential -1 at any point inside.", "tool": "run_kernel",
    "arguments": {"bundle": "froude", "kernel": "f4_morino_row_pot",
    "inputs": {"row": {"pt": {"x": 0.2, "y": -0.3, "z": -1.25}, "selfId": -1}, "body": "$body",
    "wakes": "$wakes", "flags": {"ySym": false, "hasZ": true, "twoSurfZ": 0}}},
    "expect": {"outputs.out": {"approx": -1, "abs": 1e-05}, "faultBits": 0}},
  {"note": "And 0 at any point outside.", "tool": "run_kernel", "arguments": {"bundle": "froude",
    "kernel": "f4_morino_row_pot", "inputs": {"row": {"pt": {"x": 2, "y": 0.2, "z": -1.4},
    "selfId": -1}, "body": "$body", "wakes": "$wakes", "flags": {"ySym": false, "hasZ": true,
    "twoSurfZ": 0}}}, "expect": {"outputs.out": {"approx": 0, "abs": 1e-05}}},
  {"note": "Top face centroid, selfId = bit pattern of its id 1.0: -0.5 from itself, -0.5 from the rest.",
    "tool": "run_kernel", "arguments": {"bundle": "froude", "kernel": "f4_morino_row_pot",
    "inputs": {"row": {"pt": {"x": 0, "y": 0, "z": -1}, "selfId": 1065353216}, "body": "$body",
    "wakes": "$wakes", "flags": {"ySym": false, "hasZ": true, "twoSurfZ": 0}}},
    "expect": {"outputs.out": {"approx": -1, "abs": 1e-05}}},
  {"note": "The wake strip: 4 corners, chord, imgW, gamma = 0.3.", "tool": "write_buffer",
    "arguments": {"id": "$wakes", "values": [0.5, -0.5, -1, 20.5, -0.5, -1, 20.5, 0.5, -1, 0.5, 0.5,
    -1, 1, 0.42071, 0.3]}},
  {"note": "Outside the cube and just above the wake: gamma times the four-image wake value.",
    "tool": "run_kernel", "arguments": {"bundle": "froude", "kernel": "f4_morino_row_pot",
    "inputs": {"row": {"pt": {"x": 10, "y": 0, "z": -0.999}, "selfId": -1}, "body": "$body",
    "wakes": "$wakes", "flags": {"ySym": false, "hasZ": true, "twoSurfZ": 0}}},
    "expect": {"outputs.out": {"approx": 0.15952, "rel": 0.001}}},
  {"note": "Two points, 9 f32 each: position, tangent d0, tangent d1.", "tool": "alloc_buffer",
    "arguments": {"dtype": "f32", "length": 18}, "save": {"pts": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pts", "values": [0, 0, -0.5, 0, 0, 1, 0, 0, 1, 0, 0,
    -1, 0, 0, 0, 0, 0, 1]}},
  {"note": "One panel, 60 f32: geometry, tangent d0 (none), tangent d1 (whole panel moves +z).",
    "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 60}, "save": {"pans": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pans", "values": [-0.5, -0.5, -1, 0.5, -0.5, -1, 0.5,
    0.5, -1, -0.5, 0.5, -1, 0, 0, -1, 0, 0, 1, 1, 1.4142135, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0]}},
  {"note": "Output M * N * 6 f32, pre-allocated flat so it can be read.", "tool": "alloc_buffer",
    "arguments": {"dtype": "f32", "length": 12}, "save": {"mat": "id"}},
  {"tool": "run_kernel", "arguments": {"bundle": "froude", "kernel": "bodyDual3",
    "inputs": {"pts": "$pts", "panels": "$pans"}, "out": {"out": "$mat"}}, "expect": {"faultBits": 0}},
  {"note": "Per entry (B, dB/d0, dB/d1, C, dC/d0, dC/d1). Entry 1 is the self entry, found by position.",
    "tool": "read_buffer", "arguments": {"id": "$mat"}, "expect": {"values.0": {"approx": -0.126267,
    "rel": 0.0001}, "values.1": {"approx": 0.1666667, "rel": 0.0001}, "values.2": {"approx": 0,
    "abs": 1e-06}, "values.3": {"approx": 0.1666667, "rel": 0.0001}, "values.4": {"approx": -0.367553,
    "rel": 0.0001}, "values.5": {"approx": 0, "abs": 1e-06}, "values.9": -0.5, "values.10": 0,
    "values.11": 0}}
]
```

## Viewing results

- No kernel here outputs a field or a mesh. Results are single values in `outputs` and small
  matrices; read them with `read_buffer`.
- To see the potential of one wake strip, run `wakeDual3` with `W = 1` on a grid of points and view
  the first of its three numbers per point. Lay the points out as `nx` by `ny` with the first grid
  axis fastest (point index `j * nx + i`), allocate the output as `f32` of length `3 * nx * ny`, and
  call
  `open_view_field(buffer=<out>, dims=[nx, ny], components=3, component='x', mode='slice2d', colormap='coolwarm')`.
  On a cross-section `x = const` behind the trailing edge (`y` across, `z` up) the sheet shows as a
  line with values near +0.5 on one side and -0.5 on the other, fading away from it. Row 0 is drawn
  at the bottom. If the colours are the opposite of what you expect, the corner order is reversed.
  A grid of 48 by 32 points (13,824 `f32`) fits in one `write_buffer` call.
- For the decay of a coefficient with distance, put the calls in one `run_batch` and plot the
  results with `open_view_plot(series=[{name, x, y}])`.

## Pitfalls

- **Derived fields that do not match the corners.** Nothing checks `cent`, `norm`, area or diag
  against the corners. A normal pointing the wrong way gives `C` one sign near the panel and the
  other sign far away. `diag = 0` makes every point "far": the unit square then returns
  `B = -0.159` instead of `-0.126` at 0.5 above its centre. `faultBits` stays 0 in both cases.
- **Reversed corner order** flips the sign of `C` for panels and of the wake coefficient.
- **Forgetting the self flag.** At a panel's centroid without it, `C` is 0, not -0.5. In the cube of
  the example the potential at a face centroid then comes out as -0.5 instead of -1.
- **`selfId` and float ids.** If `body` is an `f32` buffer, `selfId` is the bit pattern of the float
  in the id slot, not the number you wrote. An id slot left at `0.0` matches `selfId = 0`.
- **`bodyDual3` finds the self panel by position.** Any point within 0.01 diag of a panel centroid
  gets that panel's self term, and it has no way to mark a different panel. Do not give it
  duplicated or coincident panels.
- **`bodyDual3` and `wakeDual3` have no images** and take no `flags`. Add the mirrored points
  yourself (Pipeline step 3).
- **Incomplete tangents.** A panel tangent needs the derivatives of all 20 numbers. If only the
  corners get a tangent, entries beyond 6.5 diag come out with zero derivative.
- **Struct outputs cannot be read.** `bodyDual3` and `wakeDual3` return struct buffers that
  `read_buffer` rejects. Pass your own flat `f32` buffer (`6 * M * N` or `3 * M * W`) through `out`.
- **Wake strip corner order.** `p0` must be on the trailing edge, and the strip must run toward
  `+x`. Far downstream only the trailing edge is used, so a strip that bends away from the `x`
  direction is not followed.
- **Close to a wake sheet** the downstream form is smoothed over 0.1 `chord`. Values within that
  distance of the sheet's edges are not the sharp-sheet values.
- **Zero speed in `f1_froude_weights`** sets `faultBits` to 1 and returns meaningless component
  weights. At rest use `imgW = 1` directly.
- **`run_grad` on `f7_quad_1img` without `cotangents`** fails with `Expected object for 'Complex'`.
