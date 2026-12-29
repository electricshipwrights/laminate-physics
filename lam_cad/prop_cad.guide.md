---
title: Propeller Blade CAD Surfaces and Mesh
category: CAD & Geometry
summary: Suction and pressure surface points, a closed triangle mesh and B-spline control nets for one propeller blade, built from the radial pitch, camber, chord, skew, rake and thickness schedules that prop_vlm_grad optimizes.
---

# Propeller Blade CAD Surfaces and Mesh (`prop_cad`)

Turns six radial schedules of a propeller blade (pitch, camber, chord, skew, rake, thickness) into
solid geometry: a grid of points on the suction and pressure faces, a closed triangle mesh of the
blade, and, for CAD export, a B-spline control net through any grid of points. The schedules have
the same definitions as in `prop_vlm_grad`, so a blade optimized there is passed here by buffer id.
Each call makes **one blade**. A propeller with `Z` blades is `Z` calls with different blade
angles. There is no hub kernel: the bundle makes blades only.

Nothing here computes thrust or torque; use `prop_vlm_grad` for that. The triangle mesh has the
layout of the `tris` input of `sdf_mesh_bake` (signed distance and SDF bricks for the flow
solvers), and `open_view_mesh` and `export_stl` take it directly. For hull surfaces use `hull_cad`.

## Conventions

- **Axes.** `x` is the shaft axis, positive downstream (aft). Radius `r` is the distance from the
  `x` axis. Blade 0 stands along `+z`: with zero skew, rake and camber its mid-chord line is the
  `+z` axis. The propeller is right-handed (it turns clockwise seen from astern), so the blade on
  `+z` moves toward `+y`. Its leading edge is at `-x` and `+y`, its trailing edge at `+x` and `-y`.
  The suction face (the back) looks upstream toward `-x`, the pressure face toward `+x`.
- **Units and precision.** `prop_cad_blade_surfaces_f64` works in millimetres: `params.diamMm` is
  the diameter `D` in mm and every surface point comes back in mm. `prop_cad_blade_tris_f32`
  multiplies every coordinate by `unitScale` (0.001 gives metres) and then adds `zOffset`, in the
  output unit, to `z`. Angles are radians. Surfaces and fits are `f64`; triangles are `f32`.
- **Schedules.** Seven `f64` buffers of `NK` values, one value per radial knot:
  - `rKnots`: radius of each knot as a fraction of the tip radius, `r/R` with `R = D/2`. Strictly
    increasing. These are fractions, not metres.
  - `pitchD`: `P/D`. The pitch `P` is the axial advance of the section's helix in one turn; the
    section at radius `r` is inclined to the plane of rotation by `beta = atan(P / (2 pi r))`.
  - `chordD`: chord length over diameter, `c/D`.
  - `camberC`: maximum camber over chord, `f/c`. The camber line is the parabola
    `f * 4 s (1 - s)`, bulging toward the suction side.
  - `skewD`: shift of the section along its helix, over `D`. Positive moves it toward its trailing
    edge.
  - `rakeD`: axial shift of the section, over `D`. Positive is aft (`+x`).
  - `thickD`: maximum section thickness over diameter, `t/D`.
- **Radial interpolation.** Between knots each schedule is a natural cubic spline in `r/R`; outside
  the knot range it continues in a straight line with the end slope. Two knots give a straight
  line. After interpolation every value is clamped without warning: `pitchD` to 0.55..2.5, `chordD`
  to 0.08..0.55, `camberC` to 0..0.06, `skewD` and `rakeD` to -1..1, `thickD` to 0.005..0.08.
- **Sampling.** `rFracs` holds the `NV` radii `r/R` at which the surface is sampled, increasing.
  `sArr` holds the `NU` chord fractions `s`, increasing from 0 at the leading edge to 1 at the
  trailing edge. `tauArr` holds the thickness shape at each `s`: local thickness over maximum
  thickness, 0 to 1. The half thickness at `(s, r)` is `max(0.5 * t * tau, teHalfMinMm * s^2)`, so
  `params.teHalfMinMm` gives the trailing edge a thickness of `2 * teHalfMinMm` mm.
- **Blade angle.** `params.thetaB` turns the blade about the shaft:
  `(x, y, z) -> (x, y cos(thetaB) - z sin(thetaB), y sin(thetaB) + z cos(thetaB))`. Blade `b` of
  `Z` uses `thetaB = 2 pi b / Z`, the same placement as blade `b` in `prop_vlm_grad`.
- **Index buffers (`uvIdx`, `triIdx`).** `i32` buffers holding `0, 1, 2, ...`, of length
  `NUV = NU * NV` and `NT`. They set the output length and must be written by the caller.
- **Surface output.** Node `(i, j)`, chord index `i` and radial index `j`, is at index `i*NV + j`
  and holds 6 `f64`: the suction point `x, y, z`, then the pressure point `x, y, z`. Allocate
  `alloc_buffer('f64', 6*NU*NV)`. Every node lies at radius `rFracs[j] * D/2`.
- **Triangle output.** `NT = 4 (NU-1)(NV-1) + 2 (NV-1) + 4 (NU-2) + 2` triangles of 9 `f32` each,
  `ax, ay, az, bx, by, bz, cx, cy, cz`: allocate `alloc_buffer('f32', 9*NT)`. Order: suction face,
  `2 (NU-1)(NV-1)` triangles; pressure face, the same number; trailing-edge strip, `2 (NV-1)`; tip
  cap, `2 (NU-2) + 1`; root cap, `2 (NU-2) + 1`. All are wound counter-clockwise seen from outside.
  The mesh is closed when `sArr[0] = 0` and `tauArr[0] = 0` (see Pitfalls).
- **B-spline fit.** `grid` is one `NU` by `NV` grid of points, 3 `f64` each, point `(i, j)` at
  index `i*NV + j`: `alloc_buffer('f64', 3*NU*NV)`. `uParams` (`NU` values) and `vParams` (`NV`
  values) are the strictly increasing parameter values of the grid rows and columns, for example
  `sArr` and `rFracs`. `degU` and `degV` are 1, 2 or 3, and are lowered to the point count minus 1
  in a direction with fewer points. The output is the control net, in the layout of `grid`. The
  B-spline surface with that net passes through every grid point.
- **Knot vectors of the fit** are not returned. For degree `p` and parameters `t[0..n-1]` the knot
  vector is `p+1` copies of `t[0]`, then for `j = 1..n-p-1` the mean of `t[j..j+p-1]`, then `p+1`
  copies of `t[n-1]`. Write these into the CAD file next to the control net.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `prop_cad_blade_surfaces_f64` | step 1 | Interpolates the six schedules at the radii `rFracs` and wraps each section onto its cylinder. Returns `NU*NV` nodes, each a suction point and a pressure point in mm, for the blade at angle `params.thetaB`. |
| `prop_cad_blade_tris_f32` | step 2 | Takes the surface buffer `surf` of one blade and the grid size as `nU`, `nV`. Returns `NT` outward-wound triangles covering both faces, the trailing edge, the tip and the root, scaled by `unitScale`. This is the mesh to bake, view or export. |
| `prop_cad_bspline_fit_f64` | optional | Fits a B-spline surface of degree 1 to 3 through an `NU` by `NV` grid of points. Returns the control net. Use it to write one blade face to a NURBS CAD file; nothing else in Lam Studio reads the result. |

## Pipeline

1. Write the schedules: `rKnots` and the six schedule buffers. Coming from `prop_vlm_grad`, pass
   its six schedule buffers unchanged, write `rKnots[i] = rNodes[i] / (diam / 2)`, and set
   `diamMm = 1000 * diam`.
2. Write the sampling buffers `rFracs`, `sArr`, `tauArr` and `uvIdx`. For a blade that looks right
   use about `NU = 21` chord stations bunched toward both edges,
   `s[i] = 0.5 (1 - cos(pi i / (NU-1)))`, and about `NV = 15` radii. A usual thickness shape is the
   NACA four-digit one, `tau(s) = 10 (0.2969 sqrt(s) - 0.1260 s - 0.3516 s^2 + 0.2843 s^3 -
   0.1015 s^4)`, which is 0 at `s = 0` and peaks near 1 at `s = 0.3`.
3. For each blade `b = 0..Z-1` run `prop_cad_blade_surfaces_f64` with `thetaB = 2 pi b / Z`, then
   `prop_cad_blade_tris_f32` on its output with `unitScale = 0.001` to get metres.
4. Use the triangles. `sdf_mesh_bake` takes a blade buffer as `tris`; `open_view_mesh` and
   `export_stl` take it as `buffer`. Each blade is its own closed solid. For one mesh of the whole
   propeller allocate `9 * NT * Z` `f32` and copy blade `b` to `element_offset = 9 * NT * b` with
   `read_buffer` and `write_buffer`.
5. For a NURBS file, copy one face out of the surface buffer (values 0 to 2 of each node for
   suction, 3 to 5 for pressure) into a `3*NU*NV` buffer and run `prop_cad_bspline_fit_f64`.

## Worked example

One blade of a propeller with `D = 200` mm, constant `P/D = pi/2`, chord `c = 0.3 D = 60` mm,
thickness `t = 0.04 D = 8` mm, no camber, skew or rake, sampled at 3 radii and 3 chord stations.
At `r = 50` mm the pitch angle is `atan(100 pi / (2 pi 50)) = 45` degrees, which makes the points
easy to check by hand:

- Leading edge at `r = 50` (node 1): half a chord, 30 mm, ahead of mid-chord along the helix. That
  is `x = -30 sin(45) = -21.2132` and a wrap angle of `30 cos(45) / 50 = 0.424264` rad, so
  `y = 50 sin(0.424264) = 20.5825` and `z = 50 cos(0.424264) = 45.5671`. The thickness shape is 0
  there, so the suction and pressure points are the same point.
- Mid-chord at `r = 50` (node 4): the faces are 4 mm either side of the `+z` axis, measured
  across the section. Suction: `x = -4 cos(45) = -2.8284`, wrap angle `-4 sin(45) / 50`,
  `y = -2.8269`, `z = 49.9200`. The pressure point is its mirror image, `(2.8284, 2.8269, 49.9200)`.
- With `thetaB = pi/2` (blade 1 of 4) every point `(x, y, z)` becomes `(x, -z, y)`.
- The mesh has `4*2*2 + 2*2 + 4*1 + 2 = 26` triangles, 234 `f32`. Triangle 0 is the suction-face
  triangle of nodes `(0,0)`, `(1,0)`, `(1,1)`, so its last vertex is node 4, in metres.
- Signed distance from `sdf_mesh_eval_f32` of `sdf_mesh_bake`: the point `(0, 0, 0.05)` m is at
  mid-chord between the two faces, so it is inside (negative) and no deeper than the 4 mm half
  thickness. The point `(0, 0, 0.15)` is outside, straight above the tip cap, which is at
  `z = 0.099984`, so the distance is `0.050016`.
- B-spline fit: a 4 by 2 grid on the parabola `y = x^2 / 90` at `x = 0, 30, 60, 90`, swept from
  `z = 0` to `z = 50`. Four points and degree 3 make a single cubic Bezier span, whose control
  points for this parabola are `(0, 0)`, `(30, 0)`, `(60, 30)`, `(90, 90)`. With only 2 points
  across, `degV = 3` is lowered to 1 and `z` is unchanged.

```json lamp-example
[
  {"note": "Schedules at 3 knots, r/R = 0.2, 0.5, 1.0: P/D = pi/2, c/D = 0.3, t/D = 0.04.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"rKnots": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$rKnots", "values": [0.2, 0.5, 1.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"pitch": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pitch", "values": [
    1.5707963267948966, 1.5707963267948966, 1.5707963267948966]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"chord": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$chord", "values": [0.3, 0.3, 0.3]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"thick": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$thick", "values": [0.04, 0.04, 0.04]}},
  {"note": "A new buffer is all zeros. This one serves as camber, skew and rake.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"zero": "id"}},

  {"note": "Sampling: 3 radii, 3 chord stations (leading edge, mid-chord, trailing edge), shape 0, 1, 0.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"rFracs": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$rFracs", "values": [0.25, 0.5, 1.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"sArr": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$sArr", "values": [0.0, 0.5, 1.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"tau": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$tau", "values": [0.0, 1.0, 0.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 9}, "save": {"uvIdx": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$uvIdx", "values": [0, 1, 2, 3, 4, 5, 6, 7, 8]}},

  {"note": "Blade 0. Pre-allocate the output as f64, 6 per node, so read_buffer can read it.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 54}, "save": {"surf0": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "prop_cad", "kernel": "prop_cad_blade_surfaces_f64",
                 "inputs": {"rKnots": "$rKnots", "pitchD": "$pitch", "camberC": "$zero",
                            "chordD": "$chord", "skewD": "$zero", "rakeD": "$zero", "thickD": "$thick",
                            "rFracs": "$rFracs", "sArr": "$sArr", "tauArr": "$tau", "uvIdx": "$uvIdx",
                            "params": {"diamMm": 200.0, "teHalfMinMm": 0.5, "thetaB": 0.0}},
                 "out": {"out": "$surf0"}},
   "expect": {"faultBits": 0}},
  {"note": "Node 1 is values 6-11 (leading edge, suction = pressure). Node 4 is values 24-29 (mid-chord).",
   "tool": "read_buffer", "arguments": {"id": "$surf0"},
   "expect": {"values.6": {"approx": -21.213203, "rel": 1e-6},
              "values.7": {"approx": 20.582510, "rel": 1e-6},
              "values.8": {"approx": 45.567096, "rel": 1e-6},
              "values.9": {"approx": -21.213203, "rel": 1e-6},
              "values.10": {"approx": 20.582510, "rel": 1e-6},
              "values.11": {"approx": 45.567096, "rel": 1e-6},
              "values.24": {"approx": -2.828427, "rel": 1e-6},
              "values.25": {"approx": -2.826919, "rel": 1e-6},
              "values.26": {"approx": 49.920021, "rel": 1e-6},
              "values.27": {"approx": 2.828427, "rel": 1e-6},
              "values.28": {"approx": 2.826919, "rel": 1e-6},
              "values.29": {"approx": 49.920021, "rel": 1e-6}}},

  {"note": "Blade 1 of a 4-bladed propeller: thetaB = 2*pi/4 turns (x, y, z) into (x, -z, y).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 54}, "save": {"surf1": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "prop_cad", "kernel": "prop_cad_blade_surfaces_f64",
                 "inputs": {"rKnots": "$rKnots", "pitchD": "$pitch", "camberC": "$zero",
                            "chordD": "$chord", "skewD": "$zero", "rakeD": "$zero", "thickD": "$thick",
                            "rFracs": "$rFracs", "sArr": "$sArr", "tauArr": "$tau", "uvIdx": "$uvIdx",
                            "params": {"diamMm": 200.0, "teHalfMinMm": 0.5, "thetaB": 1.5707963267948966}},
                 "out": {"out": "$surf1"}},
   "expect": {"faultBits": 0}},
  {"note": "Suction point of node 4 on blade 1.",
   "tool": "read_buffer", "arguments": {"id": "$surf1", "element_offset": 24, "count": 3},
   "expect": {"values.0": {"approx": -2.828427, "rel": 1e-6},
              "values.1": {"approx": -49.920021, "rel": 1e-6},
              "values.2": {"approx": -2.826919, "rel": 1e-6}}},

  {"note": "Triangles of blade 0 in metres. NT = 26, so triIdx holds 0..25 and the output is 234 f32.",
   "tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 26}, "save": {"triIdx": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$triIdx", "values": [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 234}, "save": {"tris": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "prop_cad", "kernel": "prop_cad_blade_tris_f32",
                 "inputs": {"surf": "$surf0", "triIdx": "$triIdx", "nU": 3, "nV": 3,
                            "unitScale": 0.001, "zOffset": 0.0},
                 "out": {"out": "$tris"}},
   "expect": {"faultBits": 0, "outputBufs.out.length": 234}},
  {"note": "Triangle 0: its third vertex is the suction point of node 4, now in metres.",
   "tool": "read_buffer", "arguments": {"id": "$tris", "count": 9},
   "expect": {"values.6": {"approx": -0.002828427, "rel": 1e-5},
              "values.7": {"approx": -0.002826919, "rel": 1e-5},
              "values.8": {"approx": 0.049920021, "rel": 1e-5}}},

  {"note": "Signed distance at a point inside the blade and a point 50 mm beyond the tip.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 6}, "save": {"pts": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pts", "values": [0.0, 0.0, 0.05, 0.0, 0.0, 0.15]}},
  {"note": "sdf_mesh_eval_f32 works through the mesh 32 triangles at a time: 26 triangles are one chunk.",
   "tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1}, "save": {"chunks": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$chunks", "values": [0]}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "sdf_mesh_bake", "kernel": "sdf_mesh_eval_f32",
                 "inputs": {"pts": "$pts", "tris": "$tris", "chunkIdx": "$chunks"}},
   "save": {"phi": "outputs.out"},
   "expect": {"faultBits": 0}},
  {"tool": "read_buffer", "arguments": {"id": "$phi"},
   "expect": {"values.0": {"min": -0.0040, "max": -0.0035},
              "values.1": {"approx": 0.050016, "abs": 1e-5}}},

  {"note": "B-spline fit. Grid point (i, j) is 3 values at 3*(2*i + j): the parabola at z = 0 and z = 50.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 24}, "save": {"grid": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$grid", "values": [
     0.0,  0.0, 0.0,   0.0,  0.0, 50.0,
    30.0, 10.0, 0.0,  30.0, 10.0, 50.0,
    60.0, 40.0, 0.0,  60.0, 40.0, 50.0,
    90.0, 90.0, 0.0,  90.0, 90.0, 50.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 4}, "save": {"uPar": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$uPar", "values": [0.0, 1.0, 2.0, 3.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 2}, "save": {"vPar": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$vPar", "values": [0.0, 1.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 24}, "save": {"ctrl": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "prop_cad", "kernel": "prop_cad_bspline_fit_f64",
                 "inputs": {"grid": "$grid", "uParams": "$uPar", "vParams": "$vPar", "degU": 3, "degV": 3},
                 "out": {"out": "$ctrl"}},
   "expect": {"faultBits": 0}},
  {"note": "Control points (i, 0) are values 0-2, 6-8, 12-14, 18-20: y is 0, 0, 30, 90 where the data was 0, 10, 40, 90.",
   "tool": "read_buffer", "arguments": {"id": "$ctrl"},
   "expect": {"values.1": {"approx": 0.0, "abs": 1e-9},
              "values.6": {"approx": 30.0, "rel": 1e-9},
              "values.7": {"approx": 0.0, "abs": 1e-9},
              "values.12": {"approx": 60.0, "rel": 1e-9},
              "values.13": {"approx": 30.0, "rel": 1e-9},
              "values.14": {"approx": 0.0, "abs": 1e-9},
              "values.18": {"approx": 90.0, "rel": 1e-9},
              "values.19": {"approx": 90.0, "rel": 1e-9},
              "values.11": {"approx": 50.0, "rel": 1e-9}}}
]
```

## Viewing results

- One blade: `open_view_mesh(buffer=<triangle buffer>)`. Its result gives `triangleCount`,
  `vertexCount`, `boundsMin` and `boundsMax`; check that the count is `NT` and that the bounds fit
  inside the tip radius in the output unit.
- Whole propeller: copy the blades into one buffer (Pipeline step 4) and open that.
- File for another program: `export_stl(buffer=<triangle buffer>, path=...)`.
- Schedules: `open_view_plot(x_buffer=<rKnots>, y_buffer=<pitchD>, x_label='r/R', y_label='P/D')`,
  one plot per schedule.
- As a solid inside a flow solver or the raymarch viewer: bake the triangles into an SDF brick
  with `sdf_mesh_bake`.

## Pitfalls

- **One blade, no hub.** Each call returns one blade. Nothing in the bundle makes a hub or joins
  the blades to one.
- **`rKnots` is `r/R`.** `prop_vlm_grad` takes radii in metres as `rNodes`; this bundle takes
  fractions of the tip radius. Metres passed here are not detected: the schedules are read far
  outside their knots and clamped.
- **Open leading edge.** The suction and pressure faces meet at the leading edge only when
  `sArr[0] = 0` and `tauArr[0] = 0`. Otherwise the mesh has a slit along the leading edge. No
  kernel reports it, and `sdf_mesh_bake` needs a closed mesh.
- **Zero-thickness trailing edge.** With `teHalfMinMm = 0` and `tauArr` ending in 0 the trailing
  edge closes to a line and the trailing-edge strip has zero-area triangles. Keep `teHalfMinMm`
  above 0; 0.25 mm on a 250 mm propeller gives a closed mesh with no such triangles.
- **Silent clamps.** A schedule value outside the ranges listed under Radial interpolation is
  replaced by the limit. Keep an optimizer's bounds inside those ranges, or the geometry will not
  be the one that was analysed.
- **Spline overshoot.** `prop_vlm_grad` joins its nodes with straight lines; this bundle uses a
  cubic spline through the same values. They agree at the knots. Between knots a jagged schedule
  overshoots: pitch knots 1.5, 1.7, 1.0, 1.6 give a spline that ranges from 0.91 to 1.82. Smooth
  the schedules before building CAD from them.
- **Knot and radius order.** A repeated value in `rKnots`, or 0 in `rFracs`, sets `faultBits` to
  1; a single knot sets it to 9. Decreasing `rKnots` sets no fault and returns wrong geometry.
  Decreasing `rFracs` returns a mesh that is inside out.
- **`nU`, `nV` and the index buffers must match the grid.** Swapped `nU` and `nV` scramble the
  triangles; `faultBits` 8 appears only if an index runs past the surface buffer. An index buffer
  that is too short returns a shorter output and no error.
- **Unreadable output buffers.** Without `out`, the surface and triangle outputs are buffers of
  structs that `read_buffer` and `buffer_stats` cannot read. They can still be passed to the next
  kernel, to `sdf_mesh_bake`, `open_view_mesh` and `export_stl`. To read values, pass your own
  `f64` (surfaces, fit) or `f32` (triangles) buffer through `out`, as the example does.
- **Fit one face at a time.** The surface buffer interleaves suction and pressure points; `grid`
  takes one face. A degree of 0 or less sets `faultBits` to 24, and a degree above 3 with more than
  4 points sets it to 16; both return a net of zeros. Repeated or decreasing `uParams` or
  `vParams` set `faultBits` to 16.
