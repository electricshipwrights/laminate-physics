---
title: Variational B-Spline Hull CAD
category: CAD & Geometry
summary: Fits a fair bicubic B-spline half-hull to target points, tessellates it into a closed triangle mesh for viewing, STL export and SDF baking, and gives signed distance with gradients back to the targets.
---

# Variational B-Spline Hull CAD (`hull_cad`)

A hull is one bicubic B-spline surface for the starboard half, running from the keel (`v = 0`) to
the sheer (`v = 1`) and from one end (`u = 0`) to the other (`u = 1`). The bundle solves for the
control net that passes close to a set of target points while minimising thin-plate bending energy
(so the surface is fair), evaluates the surface, turns it into a closed, mirrored triangle mesh, and
computes signed distance to the hull directly from the spline. If you already have a control net,
skip the fitting kernels and go straight to tessellation.

It is geometry only. For displacement and stability use `hydrostatics`; to turn the mesh into an
SDF brick for the flow solvers (`hullwave*`, `interfoam`, `seakeeping`) use `sdf_mesh_bake`; for
propellers use `prop_cad`.

## Conventions

- **Axes and units.** `y` is transverse and the centreplane is `y = symY` (normally 0). The control
  net describes the starboard half, `y >= symY`; the port half is its mirror. `z` is up. `x` runs
  along the hull and must increase with `u`: the end face at `u = 0` (`capBow`) faces `-x` and the
  one at `u = 1` (`capTransom`) faces `+x`. `v` must run from the keel upward and outboard to the
  sheer. Any consistent length unit works. Everything is `f64` except the triangle mesh (`f32`).
- **Control net.** `nu` points along `u` times `nv` along `v`, both at least 4; `N = nu * nv`.
  Control point `(m, j)` is element `j * nu + m`, so the first `nu` elements are the keel row.
- **Knots.** Cubic and clamped. `uKnots` has `nu + 4` values: four zeros, the interior knots in
  non-decreasing order, four ones. With uniform knots there are `nu - 3` spans and the interior
  knots are `k / (nu - 3)`. `vKnots` is the same with `nv`. An interior `v` knot repeated three
  times makes a hard chine (a crease) at that `v`.
- **Span lists.** `uSpans` holds every index `i` from 3 to `nu - 1` with
  `uKnots[i + 1] > uKnots[i]` (for uniform knots: `3, 4, ..., nu - 1`); `vSpans` likewise. Their
  lengths are `NUS` and `NVS`. In `hull_vbs_eval_f64`, `uSpansQ[q]` is the index `i` with
  `uKnots[i] <= qU[q] < uKnots[i + 1]`; for `qU = 1` use the last non-empty span. Same for `v`.
- **Index buffers.** `dofIdx` is `0..N-1`, `qIdx` is `0..NQ-1` with `NQ = NUS*4 * NVS*4` (4x4 Gauss
  points per span pair), `triIdx` is `0..NT-1`. All `i32`. They carry the sizes.
- **Flat layouts.** Allocate these as plain `f64` (or `f32` for triangles) so `read_buffer` works:
  - `controls`, `targets`, `baseControls`, `pts`, and the pullback result: 3 per element, `x, y, z`.
  - `metric`: 3 per Gauss point, `lu, lv, lRef`. `lu` and `lv` are `|dS/du|` and `|dS/dv|`;
    `lRef` is the square root of the surface area and is the same in every element.
  - `hull_vbs_eval_f64` result: 9 per query, point `x, y, z`, then `dS/du`, then `dS/dv`.
  - Triangles: 9 `f32` per triangle, vertices `a, b, c` with `(b - a) x (c - a)` pointing outward.
  - SDF hits: 8 `f64` slots per query point: `phi, nrm.x, nrm.y, nrm.z, u, v, vSide, capW`. Slot 6
    (`vSide`) is an `i32` and reads as a meaningless tiny number; ignore it.
- **Matrices.** Flat `f64`, row-major: `bendMat[a*N + b]`, `cProjW[dof*NC + c]`. Kernel outputs can
  be passed on as inputs without reading them.
- **Constraints.** Constraint `c` asks the surface point at `(cU[c], cV[c])` to equal `targets[c]`,
  with least-squares weight `cW[c]`. `cSide[c]` is `1`, except for a sample that lies exactly on a
  chine and belongs to the panel on the keel side of it, which takes `-1`.
- **`params` of `hull_vbs_system_axis_f64`.** `nu`, `nv`; `stretchW` weights a membrane term that
  keeps the net from bunching (0.05 is the usual value); `symEdge` says which `v` edge lies on the
  centreplane (`0` = keel row `j = 0`, `1` = row `j = nv - 1`, `-1` = none) and `symAxis` which
  coordinate is fixed there (`1` for `y`); `rbAxis = 2` with `rbWeight` (1e7 typical) forces
  `dz/dv = 0` at that edge, giving a round bilge that meets the centreplane flat (`rbAxis = -1`
  turns it off). `fadeV`, `fadeU0`, `fadeU1`, `fadeTanW`, `fadeCurvW` describe a fading chine: a
  triple knot at `v = fadeV` whose two sides are tied together (tangent weight `fadeTanW`, 500
  typical; curvature weight `fadeCurvW`) so that it is smooth where `u <= fadeU0` and fully sharp
  where `u >= fadeU1`. Set both weights to 0 when there is none.
- **`chineLu`.** One value per `u` span. Use 1.0 everywhere unless there is a fading chine; then it
  is the mean `|dS/du|` of the rough net along the chine in that span.
- **Pins.** `pinMaskX/Y/Z` and `pinShiftX/Y/Z` have one value per control point. Mask 1 fixes that
  coordinate to the shift value. They must match `symEdge`/`symAxis`: for `symEdge = 0`,
  `symAxis = 1`, set `pinMaskY = 1` and `pinShiftY = symY` on the first `nu` elements and leave
  everything else 0.
- **Signed distance.** `phi < 0` inside the hull, `phi > 0` outside. Query points may be on either
  side; the hit is reported for the point mirrored to starboard, so negate `nrm.y` for a port-side
  point. `nrm` is the unit outward normal. `(u, v)` is the closest point on the surface. `capW` is 1
  when the closest point is on the hull skin and less than 1 when it is on a flat closing face
  (deck, transom or bow cap).
- **`params` of `hull_vbs_sdf_bake_f64`.** `nu`, `nv`, `symY`; `vChine` is the `v` of a hard chine
  (0 if none); `capDeck`, `capTransom`, `capBow` are 1 to include that closing face.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `hull_vbs_metric_f64` | fit 1 | Takes a rough control net and returns the arc-length metric `(lu, lv, lRef)` at every Gauss point. The fairing matrices use it so that bending is measured in real lengths, not in `(u, v)`. |
| `hull_vbs_fairing_mat_f64` | fit 2 | Returns one `N x N` energy matrix from the metric: `mode = 0` bending, `mode = 1` membrane stretch. Call it once for each. |
| `hull_vbs_constraint_proj_f64` | fit 3 | Returns the `N x NC` matrix of B-spline basis values at the constraint points. Call it twice: `weighted = 1` (`cProjW`, multiplied by `cW`) and `weighted = 0` (`cRaw`). |
| `hull_vbs_system_axis_f64` | fit 4 | Combines bending, stretch, constraints, the centreplane pin, round bilge and fading chine into the `N x N` system matrix for one coordinate. Call it for `axis = 0, 1, 2`. |
| `hull_vbs_solve_f64` | fit 5, `@grad` | Solves the three systems for the control net that best matches `targets`. Returns `N` control points. Its gradient gives the sensitivity of the net to every target. |
| `hull_vbs_eval_f64` | evaluate, `@grad` | Surface point and both tangents at each `(qU, qV)`. Use it for section curves, lines plans, and station offsets. |
| `hull_vbs_watertight_tris_f32` | tessellate (`f32`) | Samples the surface on `uGrid x vGrid` and returns a closed `MeshTri[F32]` triangle mesh of the whole hull: starboard skin, port mirror, deck, and optional flat end caps. This is the buffer to view, export and bake. |
| `hull_vbs_watertight_tris_f64` | tessellate (`f64`) | Same closed outward-CCW tessellation in `f64` (`Buf[MeshTri[F64], NT]`, taking precomputed `uSpansG`, `vSpansG` like `hull_vbs_eval_f64`), ready to pass directly into `hydrostatics` (`hydro_mesh_*`) with zero `f32` rounding. |
| `hull_vbs_sdf_bake_f64` | signed distance | Signed distance from each point in `pts` to the spline hull itself (no faceting error), with the normal and the closest `(u, v)`. Needs a coarse mesh from `hull_vbs_watertight_tris_f32` as `signTris` to decide inside from outside. |
| `hull_vbs_sdf_pullback_f64` | signed distance gradient | Turns `gradPhi` (the derivative of an objective with respect to `phi` at each query point) into its derivative with respect to every control point, using the hits from `hull_vbs_sdf_bake_f64`. |

## Pipeline

1. **Describe the spline.** Choose `nu` and `nv`, write `uKnots`, `vKnots`, `uSpans`, `vSpans`,
   `dofIdx` and `qIdx`. The repository's optimisation demo uses `nu = 11`, `nv = 9` with uniform
   knots.
2. **Constraints.** Write `cU`, `cV`, `cW`, `cSide` and `targets` for points on stations, keel,
   sheer and any other curves the hull must follow. Run `hull_vbs_constraint_proj_f64` twice
   (`weighted = 1` and `0`).
3. **Metric.** `hull_vbs_metric_f64` needs a rough control net. If you have none, do steps 4 and 5
   once with a metric buffer filled with 1.0, `lRef = 1` and `chineLu` all 1.0, and use that
   solution as the rough net. Read `lRef` from element 2 of the metric buffer.
4. **Assemble.** `hull_vbs_fairing_mat_f64` with `mode = 0` and `mode = 1`, then
   `hull_vbs_system_axis_f64` for `axis = 0, 1, 2`. Pass `dims: {"N": N, "NC": NC}` to the system
   kernel.
5. **Solve.** `hull_vbs_solve_f64` with the three system matrices, `cProjW`, `targets` and the pin
   buffers. Pass all-zero buffers for `fairMat` (`N*N`) and `baseControls` (`3*N`). The matrices
   depend only on the constraint positions and weights, so to move targets later, repeat this step
   alone.
6. **Tessellate.** `hull_vbs_watertight_tris_f32` with `uGrid` and `vGrid` running from 0 to 1
   (17 x 13 is enough for an SDF sign mesh; use more for display). The triangle count must be
   `NT = 4*(US-1)*(VS-1) + 2*(US-1) - (1-capBow) - (1-capTransom) + (capTransom+capBow)*(2*VS-3)`.
   `capBow = 0` or `capTransom = 0` closes that end by pulling it onto the centreplane; 1 leaves the
   section open and covers it with a flat cap.
7. **Use the mesh.** View it with `open_view_mesh`, write it with `export_stl`, or pass it as `tris`
   to `sdf_mesh_bake` (`sdf_mesh_eval_f32` takes it unchanged) to build an SDF brick.
8. **Hydrostatics.** Pass the `f64` mesh from `hull_vbs_watertight_tris_f64` straight into
   `hydrostatics` (`hydro_mesh_eval`, `hydro_mesh_eq_2dof`, `hydro_mesh_gz_curve`,
   `hydro_mesh_stability`), or widen the `f32` mesh from `hull_vbs_watertight_tris_f32` on GPU via
   `hydro_mesh_widen_f32`.
9. **Shape optimisation.** Get `phi` and hits at the nodes your flow solver needs from
   `hull_vbs_sdf_bake_f64`. After the flow solver returns the derivative of the objective with
   respect to `phi` at each node, `hull_vbs_sdf_pullback_f64` converts it to a derivative with
   respect to the control points, and `run_grad` on `hull_vbs_solve_f64` with that buffer as
   `cotangents: {"dOut": ...}` converts it to a derivative with respect to `targets`
   (`out_targets`, 3 `f64` per constraint).

## Worked example

A flat-sided wedge hull: length 4, half-beam 0.6 at the sheer (`z = 0`), keel at `z = -0.4`, the
same V section from end to end. The starboard side is a plane, so one cubic span each way
(`nu = nv = 4`) represents it exactly, and a plane has no bending energy: the fitted net must
return the 4x4 grid of targets, for example `(4/3, 0.2, -0.2667)` at `m = 1, j = 1`.

Expected numbers. The metric is `lu = 4` (hull length per unit `u`), `lv = sqrt(0.6^2 + 0.4^2) =
0.7211`, `lRef = sqrt(4 * 0.7211) = 1.6984`. The surface at `(0.5, 0.5)` is `(2, 0.3, -0.2)` with
tangents `(4, 0, 0)` and `(0, 0.6, 0.4)`. The point `(2, 0, -0.1)` is inside, 0.1 below the deck,
so `phi = -0.1`. The point `(2, 0.5, -0.5)` is outside the starboard side at distance
`(0.4*0.5 + 0.6*0.5 - 0.24) / 0.7211 = 0.3606`, closest to `(u, v) = (0.5, 0.5)`, with outward
normal `(0, 0.5547, -0.8321)`. The mesh-based and spline-based distances agree because the hull is
flat.

Gradients, for the objective "`phi` at the second point". Moving a control point outward along the
normal lowers `phi` by its basis weight, which at `(0.5, 0.5)` is `(3/8)^2` for `m = 1, j = 1`:
`(0, -0.0780, 0.1170)`. With 16 strongly weighted constraints on 16 control points the surface
interpolates the targets, so the weight of target `(1/3, 1/3)` at `(0.5, 0.5)` is the cubic
Lagrange value `(9/16)^2`: `(0, -0.1755, 0.2633)`.

```json lamp-example
[
  {"note": "nu = nv = 4: one cubic span each way. The same clamped knot vector and span list serve u and v.",
    "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 8}, "save": {"knots": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$knots", "values": [0, 0, 0, 0, 1, 1, 1, 1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1}, "save": {"span": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$span", "values": [3]}},
  {"note": "0..15 is both dofIdx (N = 16) and qIdx (NQ = 1*4 * 1*4 = 16).", "tool": "alloc_buffer",
    "arguments": {"dtype": "i32", "length": 16}, "save": {"iota": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$iota", "values": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 12, 13, 14, 15]}},
  {"note": "16 constraints on a 4x4 (u, v) grid: the surface at (cU[c], cV[c]) should equal targets[c].",
    "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 16}, "save": {"cU": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$cU", "values": [0.0, 0.3333333, 0.6666667, 1.0, 0.0,
    0.3333333, 0.6666667, 1.0, 0.0, 0.3333333, 0.6666667, 1.0, 0.0, 0.3333333, 0.6666667, 1.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 16}, "save": {"cV": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$cV", "values": [0.0, 0.0, 0.0, 0.0, 0.3333333,
    0.3333333, 0.3333333, 0.3333333, 0.6666667, 0.6666667, 0.6666667, 0.6666667, 1.0, 1.0, 1.0, 1.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 16}, "save": {"cW": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$cW", "values": [1000000.0, 1000000.0, 1000000.0,
    1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0,
    1000000.0, 1000000.0, 1000000.0, 1000000.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 16}, "save": {"cSide": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$cSide", "values": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 48}, "save": {"targets": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$targets", "values": [0.0, 0.0, -0.4, 1.3333333, 0.0,
    -0.4, 2.6666667, 0.0, -0.4, 4.0, 0.0, -0.4, 0.0, 0.2, -0.2666667, 1.3333333, 0.2, -0.2666667,
    2.6666667, 0.2, -0.2666667, 4.0, 0.2, -0.2666667, 0.0, 0.4, -0.1333333, 1.3333333, 0.4, -0.1333333,
    2.6666667, 0.4, -0.1333333, 4.0, 0.4, -0.1333333, 0.0, 0.6, 0.0, 1.3333333, 0.6, 0.0, 2.6666667,
    0.6, 0.0, 4.0, 0.6, 0.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 48}, "save": {"metric": "id"}},
  {"note": "Metric of a rough net. Here the 4x4 target grid is itself a usable rough net (see Pipeline step 3).",
    "tool": "run_kernel", "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_metric_f64",
    "inputs": {"controls": "$targets", "uKnots": "$knots", "vKnots": "$knots", "uSpans": "$span",
    "vSpans": "$span", "qIdx": "$iota", "nu": 4}, "out": {"out": "$metric"}}},
  {"note": "(lu, lv, lRef) at the first Gauss point. Keep lRef for the system kernel.",
    "tool": "read_buffer", "arguments": {"id": "$metric", "count": 3}, "save": {"lRef": "values.2"},
    "expect": {"values.0": {"approx": 4.0, "rel": 1e-06}, "values.1": {"approx": 0.7211103,
    "rel": 1e-06}, "values.2": {"approx": 1.6983643, "rel": 1e-06}}},
  {"tool": "run_kernel", "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_fairing_mat_f64",
    "inputs": {"dofIdx": "$iota", "uKnots": "$knots", "vKnots": "$knots", "uSpans": "$span",
    "vSpans": "$span", "metric": "$metric", "nu": 4, "mode": 0}}, "save": {"bend": "outputs.out"}},
  {"tool": "run_kernel", "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_fairing_mat_f64",
    "inputs": {"dofIdx": "$iota", "uKnots": "$knots", "vKnots": "$knots", "uSpans": "$span",
    "vSpans": "$span", "metric": "$metric", "nu": 4, "mode": 1}}, "save": {"stretch": "outputs.out"}},
  {"tool": "run_kernel", "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_constraint_proj_f64",
    "inputs": {"dofIdx": "$iota", "uKnots": "$knots", "vKnots": "$knots", "cU": "$cU", "cV": "$cV",
    "cW": "$cW", "cSide": "$cSide", "nu": 4, "nv": 4, "weighted": 1}},
    "save": {"cProjW": "outputs.out"}},
  {"tool": "run_kernel", "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_constraint_proj_f64",
    "inputs": {"dofIdx": "$iota", "uKnots": "$knots", "vKnots": "$knots", "cU": "$cU", "cV": "$cV",
    "cW": "$cW", "cSide": "$cSide", "nu": 4, "nv": 4, "weighted": 0}}, "save": {"cRaw": "outputs.out"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 1}, "save": {"one": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$one", "values": [1.0]}},
  {"note": "One system matrix per axis (0 = x, 1 = y, 2 = z). N and NC must be passed in dims.",
    "tool": "run_kernel", "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_system_axis_f64",
    "inputs": {"bendMat": "$bend", "stretchMat": "$stretch", "cProjW": "$cProjW", "cRaw": "$cRaw",
    "uKnots": "$knots", "vKnots": "$knots", "uSpans": "$span", "chineLu": "$one", "lRef": "$lRef",
    "params": {"nu": 4, "nv": 4, "stretchW": 0.05, "fadeV": 0.0, "fadeU0": 0.0, "fadeU1": 1.0,
    "fadeTanW": 0.0, "fadeCurvW": 0.0, "symEdge": 0, "symAxis": 1, "rbAxis": -1, "rbWeight": 0.0},
    "axis": 0}, "dims": {"N": 16, "NC": 16}}, "save": {"sysX": "outputs.out"}},
  {"tool": "run_kernel", "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_system_axis_f64",
    "inputs": {"bendMat": "$bend", "stretchMat": "$stretch", "cProjW": "$cProjW", "cRaw": "$cRaw",
    "uKnots": "$knots", "vKnots": "$knots", "uSpans": "$span", "chineLu": "$one", "lRef": "$lRef",
    "params": {"nu": 4, "nv": 4, "stretchW": 0.05, "fadeV": 0.0, "fadeU0": 0.0, "fadeU1": 1.0,
    "fadeTanW": 0.0, "fadeCurvW": 0.0, "symEdge": 0, "symAxis": 1, "rbAxis": -1, "rbWeight": 0.0},
    "axis": 1}, "dims": {"N": 16, "NC": 16}}, "save": {"sysY": "outputs.out"}},
  {"tool": "run_kernel", "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_system_axis_f64",
    "inputs": {"bendMat": "$bend", "stretchMat": "$stretch", "cProjW": "$cProjW", "cRaw": "$cRaw",
    "uKnots": "$knots", "vKnots": "$knots", "uSpans": "$span", "chineLu": "$one", "lRef": "$lRef",
    "params": {"nu": 4, "nv": 4, "stretchW": 0.05, "fadeV": 0.0, "fadeU0": 0.0, "fadeU1": 1.0,
    "fadeTanW": 0.0, "fadeCurvW": 0.0, "symEdge": 0, "symAxis": 1, "rbAxis": -1, "rbWeight": 0.0},
    "axis": 2}, "dims": {"N": 16, "NC": 16}}, "save": {"sysZ": "outputs.out"}},
  {"note": "Buffers left at zero: fairMat, baseControls, and the masks and shifts that are not used.",
    "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 256}, "save": {"zeroNN": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 48}, "save": {"zero48": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 16}, "save": {"zero16": "id"}},
  {"note": "The keel row (first nu = 4 dofs) is pinned to y = 0: mask 1 there, shift 0.",
    "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 16}, "save": {"pinY": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pinY", "values": [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 48}, "save": {"ctrl": "id"}},
  {"note": "Solve for the fair control net (3 f64 per control point).", "tool": "run_kernel",
    "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_solve_f64", "inputs": {"sysX": "$sysX",
    "sysY": "$sysY", "sysZ": "$sysZ", "fairMat": "$zeroNN", "cProjW": "$cProjW", "targets": "$targets",
    "baseControls": "$zero48", "pinMaskX": "$zero16", "pinMaskY": "$pinY", "pinMaskZ": "$zero16",
    "pinShiftX": "$zero16", "pinShiftY": "$zero16", "pinShiftZ": "$zero16"}, "out": {"out": "$ctrl"}},
    "expect": {"faultBits": 0}},
  {"note": "Control point m = 1, j = 1 (dof 5): (4/3, 0.2, -0.2667).", "tool": "read_buffer",
    "arguments": {"id": "$ctrl", "element_offset": 15, "count": 3},
    "expect": {"values.0": {"approx": 1.3333333, "abs": 0.001}, "values.1": {"approx": 0.2,
    "abs": 0.001}, "values.2": {"approx": -0.2666667, "abs": 0.001}}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 1}, "save": {"half": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$half", "values": [0.5]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"surf": "id"}},
  {"note": "Surface point and tangents at (u, v) = (0.5, 0.5).", "tool": "run_kernel",
    "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_eval_f64", "inputs": {"controls": "$ctrl",
    "uKnots": "$knots", "vKnots": "$knots", "qU": "$half", "qV": "$half", "uSpansQ": "$span",
    "vSpansQ": "$span", "nu": 4}, "out": {"out": "$surf"}}},
  {"note": "pt = (2, 0.3, -0.2), dU = (4, 0, 0), dV = (0, 0.6, 0.4).", "tool": "read_buffer",
    "arguments": {"id": "$surf"}, "expect": {"values.0": {"approx": 2.0, "abs": 0.001},
    "values.1": {"approx": 0.3, "abs": 0.001}, "values.2": {"approx": -0.2, "abs": 0.001},
    "values.3": {"approx": 4.0, "abs": 0.001}, "values.7": {"approx": 0.6, "abs": 0.001},
    "values.8": {"approx": 0.4, "abs": 0.001}}},
  {"note": "Tessellate on a 3x3 (u, v) grid with both end caps: NT = 4*2*2 + 2*2 + 2*(1 + 2*1) = 26 triangles, 9 f32 each.",
    "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"grid": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$grid", "values": [0, 0.5, 1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 26}, "save": {"triIdx": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$triIdx", "values": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 234}, "save": {"tris": "id"}},
  {"tool": "run_kernel", "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_watertight_tris_f32",
    "inputs": {"controls": "$ctrl", "uKnots": "$knots", "vKnots": "$knots", "uGrid": "$grid",
    "vGrid": "$grid", "triIdx": "$triIdx", "nu": 4, "nv": 4, "symY": 0.0, "capTransom": 1,
    "capBow": 1}, "out": {"out": "$tris"}}, "expect": {"faultBits": 0}},
  {"note": "The mesh spans x = 0..4 and, with the port mirror, y = -0.6..0.6.", "tool": "buffer_stats",
    "arguments": {"id": "$tris"}, "expect": {"nanCount": 0, "min": {"approx": -0.6, "abs": 0.001},
    "max": {"approx": 4.0, "abs": 0.001}}},
  {"note": "Two query points: inside, 0.1 under the deck; outside, off the starboard side.",
    "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 6}, "save": {"pts32": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pts32", "values": [2, 0, -0.1, 2, 0.5, -0.5]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1}, "save": {"chunk": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$chunk", "values": [0]}},
  {"note": "Signed distance to the triangle mesh (f32). chunkIdx is 0..ceil(NT/32)-1.",
    "tool": "run_kernel", "arguments": {"bundle": "sdf_mesh_bake", "kernel": "sdf_mesh_eval_f32",
    "inputs": {"pts": "$pts32", "tris": "$tris", "chunkIdx": "$chunk"}},
    "save": {"phiMesh": "outputs.out"}},
  {"tool": "read_buffer", "arguments": {"id": "$phiMesh"}, "expect": {"values.0": {"approx": -0.1,
    "abs": 0.001}, "values.1": {"approx": 0.3605551, "abs": 0.001}}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 6}, "save": {"pts64": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pts64", "values": [2, 0, -0.1, 2, 0.5, -0.5]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 5}, "save": {"seeds": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$seeds", "values": [0, 0.25, 0.5, 0.75, 1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 16}, "save": {"hits": "id"}},
  {"note": "Signed distance straight from the spline (f64). 8 slots per hit: phi, nrm.x, nrm.y, nrm.z, u, v, vSide, capW.",
    "tool": "run_kernel", "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_sdf_bake_f64",
    "inputs": {"controls": "$ctrl", "uKnots": "$knots", "vKnots": "$knots", "seedU": "$seeds",
    "seedV": "$seeds", "signTris": "$tris", "pts": "$pts64", "params": {"nu": 4, "nv": 4, "symY": 0.0,
    "vChine": 0.0, "capDeck": 1, "capTransom": 1, "capBow": 1}}, "out": {"out": "$hits"}}},
  {"tool": "read_buffer", "arguments": {"id": "$hits"}, "expect": {"values.0": {"approx": -0.1,
    "abs": 0.001}, "values.8": {"approx": 0.3605551, "abs": 0.001}, "values.10": {"approx": 0.5547002,
    "abs": 0.001}, "values.11": {"approx": -0.8320503, "abs": 0.001}, "values.12": {"approx": 0.5,
    "abs": 0.001}, "values.13": {"approx": 0.5, "abs": 0.001}}},
  {"note": "Objective L = phi at the second point: dL/dphi = (0, 1). Pull it back to the control points.",
    "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 2}, "save": {"gradPhi": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$gradPhi", "values": [0, 1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 48}, "save": {"dCtrl": "id"}},
  {"tool": "run_kernel", "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_sdf_pullback_f64",
    "inputs": {"dofIdx": "$iota", "uKnots": "$knots", "vKnots": "$knots", "hits": "$hits",
    "gradPhi": "$gradPhi", "nu": 4, "nv": 4}, "out": {"out": "$dCtrl"}}},
  {"note": "dL/dP at dof 5 = -nrm * (3/8)^2.", "tool": "read_buffer", "arguments": {"id": "$dCtrl",
    "element_offset": 15, "count": 3}, "expect": {"values.0": {"approx": 0.0, "abs": 1e-06},
    "values.1": {"approx": -0.0780047, "abs": 0.001}, "values.2": {"approx": 0.1170071, "abs": 0.001}}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 48}, "save": {"dTargets": "id"}},
  {"note": "Back through the solve: seed with dL/dP, read dL/dtargets.", "tool": "run_grad",
    "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_solve_f64", "inputs": {"sysX": "$sysX",
    "sysY": "$sysY", "sysZ": "$sysZ", "fairMat": "$zeroNN", "cProjW": "$cProjW", "targets": "$targets",
    "baseControls": "$zero48", "pinMaskX": "$zero16", "pinMaskY": "$pinY", "pinMaskZ": "$zero16",
    "pinShiftX": "$zero16", "pinShiftY": "$zero16", "pinShiftZ": "$zero16"},
    "cotangents": {"dOut": "$dCtrl"}, "grad_out": {"out_targets": "$dTargets"}}},
  {"note": "dL/dtarget at constraint 5 = -nrm * (9/16)^2.", "tool": "read_buffer",
    "arguments": {"id": "$dTargets", "element_offset": 15, "count": 3},
    "expect": {"values.0": {"approx": 0.0, "abs": 1e-06}, "values.1": {"approx": -0.1755106,
    "abs": 0.001}, "values.2": {"approx": 0.2632659, "abs": 0.001}}}
]
```

## Viewing results

- Hull in 3D: `open_view_mesh(buffer=<triangle buffer>, id='hull_3d', title='Hull')`. Reuse the
  same `id` after each change to update the window in place.
- STL: `export_stl(buffer=<triangle buffer>, path='hull.stl')`.
- Signed distance field: put the query points on a regular grid with `x` varying fastest, run
  `sdf_mesh_eval_f32`, and call
  `open_view_field(buffer=<phi>, dims=[nx, ny, nz], mode='orthoslice3d', colormap='coolwarm')`.
- Sections and lines plans: evaluate a row of points at fixed `u` (or fixed `v`) with
  `hull_vbs_eval_f64`, read them, and plot `z` against `y` (or `y` against `x`) with
  `open_view_plot`.

## Pitfalls

- **Struct outputs cannot be read.** Every output except the matrices is a struct buffer (control
  points, metric, evaluation, triangles, hits, pullback); `read_buffer` and `buffer_stats` reject
  them when they are auto-allocated. Pre-allocate
  a flat buffer of the sizes given under Conventions and pass it through `out`, as the example does.
  An auto-allocated triangle buffer still works as input to `open_view_mesh`, `export_stl` and
  `sdf_mesh_eval_f32`.
- **`Missing dimension 'N'`** from `hull_vbs_system_axis_f64` means `dims` was not passed.
- **Wrong span index.** `hull_vbs_eval_f64` trusts `uSpansQ` and `vSpansQ`. A wrong index returns a
  wrong point with `faultBits = 0`.
- **Inside-out mesh.** If `x` decreases with `u`, or `v` runs from sheer to keel, the triangles
  face inward. The mesh looks normal in a viewer, but its volume is negative and every signed
  distance has the wrong sign.
- **`vGrid[0]` must be 0.** The tessellator forces the first `vGrid` row onto the centreplane. If
  that row is not the keel the hull is deformed.
- **Wrong `NT`.** If `triIdx` is longer than the formula the extra triangles are degenerate and
  `faultBits` is non-zero; if shorter the mesh has holes.
- **Singular system.** With no effective constraints (for example all `cW` zero)
  `hull_vbs_solve_f64` returns all zeros and a non-zero `faultBits`. Check `faultBits` after every
  solve.
- **Pins that do not match.** If `pinMaskY` does not mark the row that `symEdge` pins, that row
  comes back with large wrong `y` values and `faultBits = 0`.
- **Weak constraints.** The fit is a compromise between targets and fairness. Weights of 1e5 to
  1e6 per sample (what the repository's scripts use) follow the targets closely. At 1e3 the
  fairing visibly smooths targets away: in the example the sensitivity to one target drops by 30%.
- **Caps must agree.** Give `hull_vbs_sdf_bake_f64` the same `capTransom` and `capBow` that made
  its `signTris`. With a hard chine, set `vChine` and include the chine's `v` in `vGrid` so the
  crease falls on mesh edges.
- **Seeds.** `seedU` and `seedV` are starting points for the closest-point search; 25 and 17 evenly
  spaced values are typical. Only the first 32 `seedV` values are used.
- **Faceting.** `sdf_mesh_eval_f32` measures distance to the triangles, so a coarse mesh of a
  curved hull is off by the chord error. `hull_vbs_sdf_bake_f64` measures to the spline.
- **Hydrostatics mesh resolution.** `hydrostatics` (`hydro_mesh_*`) integrates closed `MeshTri[F64]`
  meshes directly via the Divergence Theorem — use `hull_vbs_watertight_tris_f64` (Pipeline step 8)
  with a fine enough `(uGrid, vGrid)` sampling (and `capDeck`/`capTransom`/`capBow` closed) so
  chordal faceting error is negligible. Compare hulls with the same tessellation recipe.
