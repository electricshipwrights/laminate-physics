---
title: Hull Hydrostatics, Equilibrium and Stability
category: Hydrodynamics & Potential Flow
summary: Displaced volume, centre of buoyancy, BM_L, sinkage and trim equilibrium, and GZ stability curves for a hull given as station polygons, with gradients for shape optimization.
---

# Hull Hydrostatics, Equilibrium and Stability (`hydrostatics`)

Integrates a hull described by transverse station polygons to get displaced volume, centre of
buoyancy and longitudinal metacentric radius at a fixed waterline, solves for the floating position
(sinkage, or sinkage and trim) that carries a target displacement, and sweeps heel angles for a GZ
righting-arm curve. Everything is `f64` and each call takes a few milliseconds at most, so use it to
check displacement and stability before and after every change to a hull, and before any wave-drag
run.

It takes station polygons, not meshes or SDF bricks. For a triangle mesh clipped at a wavy free
surface use `hullwave_surface` (`hw_surf_hydrostatics_*`).

## Conventions

- **Axes and units.** `x` runs along the hull, `y` is transverse, `z` is up. Any consistent length
  unit works; volumes come back in that unit cubed. Angles are radians.
- **Station polygon.** Each station is `x` plus 8 vertices `(y, z)`, listed **counter-clockwise**
  when looking along `+x` with `y` to the right and `z` up. A clockwise polygon silently
  integrates to zero. Use the full section (both sides of the centreline), closed implicitly from the
  last vertex back to the first. A section with fewer than 8 vertices repeats its last vertex.
- **Hull buffer (`hull` in `g2`, `g4`, `m1`, `m2`).** `S` stations of 17 `f64` each:
  `x, y0, z0, y1, z1, ..., y7, z7`. Allocate `alloc_buffer(dtype='f64', length=17*S)`. Stations must
  be in increasing `x`; `S` can be any count from 2 up, and is inferred from the buffer length.
- **Hull value (`hull` in `g3`, `g5`, `g6`).** These kernels take the hull inline, as exactly 9
  stations: a JSON array of 9 items `[x, [{"re": y, "im": z}, ... 8 vertices]]`. With fewer than 9
  stations, repeat the last one.
- **Waterline and attitude.** `zwl` is the waterline height in hull coordinates, so draft is
  `zwl - z_keel`. `phi` is heel and `theta` is trim, both about the hull origin. Positive `theta`
  raises the `+x` end of the hull, so weight moved toward `+x` gives a negative `theta`.
- **Weight.** `targetVol` is displacement as a volume (mass / water density). `lcg` is the `x` of the
  centre of gravity and `kg` is its `z`, both in hull coordinates. `kg` is measured from `z = 0`,
  **not** from the keel.
- **Results.** Volume is in length cubed. The centre of buoyancy is in world axes. `GZ` is the
  righting arm: positive pushes the hull back upright for positive `phi`.
- **Tuple results are nested pairs.** A 4-tuple `(a, b, c, d)` comes back as
  `{"_1": a, "_2": {"_1": b, "_2": {"_1": c, "_2": d}}}`.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `g1_section_hydro` | fixed waterline, `@grad` | One section polygon (`poly`, `V` vertices, 2 `f64` each) at heel `phi` and waterline `zwl`. Returns `{x: submerged area, y: first moment in y, z: first moment in z}`. |
| `g2_hull_volume_cb` | fixed waterline | Whole hull at heel `phi`, waterline `zwl`, zero trim. Returns `(volume, cb_x, cb_y, cb_z)`. Fastest volume check. |
| `g4_pitched_hull_cb` | fixed waterline, `@grad` | Same as `g2` with trim `theta`. Returns `(volume, cb_x, cb_y, cb_z)`. |
| `m1_hull_hydro_bml` | fixed waterline, `@grad` | Whole hull at heel `phi`, waterline `zwl`. Returns `(volume, ({x, y, z} centre of buoyancy, BM_L))`. Use this one when you also need longitudinal stability. |
| `g3_equilibrium_zwl` | equilibrium, `@grad` | Sinkage only: the `zwl` at which a 9-station hull at heel `phi` displaces `targetVol`. Returns `zwl`. |
| `m2_hull_equilibrium` | equilibrium, `@grad` | Sinkage and trim for any station count: solves `zwl` and `theta` so buoyancy equals `targetVol` and its centre sits over `lcg`. `mYExtVol` adds an external pitching moment divided by `rho * g` (0 for a static float). `zwl0`, `theta0` are the starting guess. Returns `{x: zwl, y: theta, z: GZ}`. |
| `g5_batch_2dof_eq` | stability sweep | For each heel in the `heels` buffer (`H` angles), the free-trim equilibrium of a 9-station hull. Returns a buffer of `H` triples `(zwl, theta, GZ)`: the GZ curve. |
| `g6_free_trim_stability` | stability sweep | Same sweep as `g5`, reduced to `(trim at first heel, max GZ, angle of vanishing stability, area under GZ up to that angle)`. |

## Pipeline

1. Build the station data once: the `hull` buffer for `g2`/`g4`/`m1`/`m2`, and the 9-station inline
   array for `g3`/`g5`/`g6` if you need a stability sweep.
2. Check the as-drawn hull at its design waterline with `m1_hull_hydro_bml`.
3. Float it: `m2_hull_equilibrium` with the real `targetVol`, `lcg` and `kg` gives sinkage, trim and
   GZ at one heel angle.
4. For a GZ curve, write the heel angles into an `f64` buffer and run `g5_batch_2dof_eq`
   (every point) or `g6_free_trim_stability` (summary numbers).
5. For optimization, call the `@grad` kernels through `run_grad`. The gradient with respect to
   `hull` has the same 17-per-station layout as the input.

## Worked example

A box barge 4 long, 1 wide, 1 deep, centred on `z = 0` (keel at `z = -0.5`), described by 5
stations. At `zwl = 0` it displaces `4 * 1 * 0.5 = 2`, with the centre of buoyancy at half draft
(`z = -0.25`) and `BM_L = (1 * 4^3 / 12) / 2 = 2.667`. Carrying `targetVol = 1` it floats at draft
0.25, so `zwl = -0.25`. The gradient of volume with respect to `zwl` is the waterplane area, 4.

```json lamp-example
[
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 85}, "save": {"hull": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$hull", "values": [
    0, -0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5,
    1, -0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5,
    2, -0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5,
    3, -0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5,
    4, -0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5]}},

  {"note": "Volume, centre of buoyancy and BM_L at the design waterline.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hydrostatics", "kernel": "m1_hull_hydro_bml",
                 "inputs": {"hull": "$hull", "phi": 0.0, "zwl": 0.0}},
   "expect": {"outputs.out._1": {"approx": 2.0, "rel": 1e-9},
              "outputs.out._2._1.x": {"approx": 2.0, "rel": 1e-9},
              "outputs.out._2._1.z": {"approx": -0.25, "rel": 1e-9},
              "outputs.out._2._2": {"approx": 2.6666667, "rel": 1e-6}}},

  {"note": "Float it at half the displacement: sinkage, trim and GZ.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hydrostatics", "kernel": "m2_hull_equilibrium",
                 "inputs": {"hull": "$hull", "phi": 0.0, "lcg": 2.0, "kg": -0.2, "targetVol": 1.0,
                            "mYExtVol": 0.0, "zwl0": 0.0, "theta0": 0.0}},
   "expect": {"outputs.out.x": {"approx": -0.25, "rel": 1e-9},
              "outputs.out.y": {"approx": 0.0, "abs": 1e-9},
              "outputs.out.z": {"approx": 0.0, "abs": 1e-9}}},

  {"note": "GZ curve at 0, 0.1 and 0.2 rad. Pre-allocate the output as f64 so read_buffer can read it.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"heels": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$heels", "values": [0.0, 0.1, 0.2]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"curve": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hydrostatics", "kernel": "g5_batch_2dof_eq",
                 "inputs": {"lcg": 2.0, "kg": -0.2, "targetVol": 1.0, "heels": "$heels", "hull": [
    [0, [{"re": -0.5, "im": -0.5}, {"re": 0.5, "im": -0.5}, {"re": 0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}]],
    [1, [{"re": -0.5, "im": -0.5}, {"re": 0.5, "im": -0.5}, {"re": 0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}]],
    [2, [{"re": -0.5, "im": -0.5}, {"re": 0.5, "im": -0.5}, {"re": 0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}]],
    [3, [{"re": -0.5, "im": -0.5}, {"re": 0.5, "im": -0.5}, {"re": 0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}]],
    [4, [{"re": -0.5, "im": -0.5}, {"re": 0.5, "im": -0.5}, {"re": 0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}]],
    [4, [{"re": -0.5, "im": -0.5}, {"re": 0.5, "im": -0.5}, {"re": 0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}]],
    [4, [{"re": -0.5, "im": -0.5}, {"re": 0.5, "im": -0.5}, {"re": 0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}]],
    [4, [{"re": -0.5, "im": -0.5}, {"re": 0.5, "im": -0.5}, {"re": 0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}]],
    [4, [{"re": -0.5, "im": -0.5}, {"re": 0.5, "im": -0.5}, {"re": 0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}, {"re": -0.5, "im": 0.5}]]]},
                 "out": {"out": "$curve"}}},
  {"note": "Values are (zwl, theta, GZ) per heel. GZ at 0.1 rad is positive: the barge rights itself.",
   "tool": "read_buffer", "arguments": {"id": "$curve"},
   "expect": {"values.0": {"approx": -0.25, "rel": 1e-9},
              "values.5": {"approx": 0.015973, "rel": 1e-3},
              "values.8": {"approx": 0.032816, "rel": 1e-3}}},

  {"note": "Gradient of volume: seed the volume output with 1. d(volume)/d(zwl) is the waterplane area.",
   "tool": "run_grad",
   "arguments": {"bundle": "hydrostatics", "kernel": "m1_hull_hydro_bml",
                 "inputs": {"hull": "$hull", "phi": 0.0, "zwl": 0.0},
                 "cotangents": {"dOut": {"_1": 1.0, "_2": {"_1": {"x": 0.0, "y": 0.0, "z": 0.0}, "_2": 0.0}}}},
   "expect": {"gradOutputs.out_zwl": {"approx": 4.0, "rel": 1e-9}}}
]
```

## Viewing results

- GZ curve: `open_view_plot(series=[{name: 'GZ', x: <heels>, y: <every third value, offset 2>}], x_label='heel (rad)', y_label='GZ')`.
- Hydrostatic table across drafts: run `m1_hull_hydro_bml` for several `zwl` in one `run_batch` and
  plot volume and `BM_L` against draft.
- There is no geometry here to view. To see the hull itself, tessellate it with `hull_cad` and call
  `open_view_mesh`.

## Pitfalls

- **Zero volume with no error** means the station polygons are clockwise, or `zwl` is below the keel.
- **`kg` from the keel.** `kg` is the `z` of the centre of gravity in hull coordinates. If your keel
  is not at `z = 0`, convert before calling, or GZ will be badly wrong.
- **Unreadable output buffer.** `g5_batch_2dof_eq` returns a buffer of structs; `read_buffer` and
  `buffer_stats` only read plain `f64`/`f32`/integer buffers. Pass your own `f64` buffer of length
  `3 * H` through `out` (as in the example) and read that.
- **9 stations exactly** for `g3`, `g5` and `g6`. For any other count use `m2_hull_equilibrium`, or
  resample to 9. Repeated final stations are free: they add zero volume.
- **Unreachable displacement.** If `targetVol` exceeds the hull's total enclosed volume the
  equilibrium kernels still return numbers, but they are meaningless (a box of volume 4 asked to
  carry 10 reports `zwl = 450`). The call does not fail: the only sign is a non-zero `faultBits`
  in the result. Check `faultBits` after every equilibrium call, and compare `targetVol` against
  `g2_hull_volume_cb` at deck height when it is set.
- **Compare like with like.** Before comparing wave drag between two candidate hulls, confirm with
  `m2_hull_equilibrium` that they float at the same displacement.
