---
title: Watertight Mesh Hydrostatics, SE(3) Equilibrium and Stability
category: Hydrodynamics & Potential Flow
summary: Exact closed-mesh displaced volume, CB, wetted area, waterplane area, BM_T, BM_L, 1-DOF/2-DOF SE(3) equilibrium, and free-trim GZ stability curves with @grad differentiation.
---

# Watertight Mesh Hydrostatics, SE(3) Equilibrium and Stability (`hydrostatics`)

Integrates any closed, outward-oriented triangle mesh (`MeshTri[F64]`) under a canonical `SE(3)`
rigid-body pose (`RigidPose[F64]`) against the calm still-water plane `z = 0`. Computes exact
submerged volume, centre of buoyancy, wetted surface area, waterplane area, centre of flotation,
transverse and longitudinal metacentric radii (`BM_T`, `BM_L`), coupled 1-DOF/2-DOF equilibrium,
and batched free-trim `GZ` righting-arm curves with zero station-polygon truncation. Handles
arbitrary hull topologies — monohulls, catamarans, trimarans, SWATHs, bulbs, stepped hulls, and
moonpools — identically.

Everything runs in `f64` (`df64` on Apple Metal GPU) with exact 3D Divergence Theorem volume
moments and 2D Green's Theorem waterplane cut-edge integrals. For wavy free-surface pressure
integration use `hullwave_surface` (`hw_surf_hydrostatics_*`).

## Conventions

- **Axes and units.** `+x` forward (bow), `+y` port, `+z` up, still water at `z = 0`. Any
  consistent length unit works; areas come back in `L^2`, volumes in `L^3`. Angles are radians.
- **Mesh buffer (`tris`).** `NT` closed, outward-CCW triangles (`(b - a) x (c - a)` points outward),
  packed as `9` floats per triangle (`a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z`). Allocate
  `alloc_buffer(dtype='f64', length=9*NT)` for `MeshTri[F64]` (or widen an `f32` mesh from
  `cad_import` / `hull_cad` on GPU via `hydro_mesh_widen_f32`). `NT` is inferred from buffer length.
- **SE(3) pose (`RigidPose[F64]`).** JSON object:
  `{"cg": {"x": ..., "y": ..., "z": ...}, "pivot": {"x": ..., "y": ..., "z": ...}, "quat": {"wx": {"re": qw, "im": qx}, "yz": {"re": qy, "im": qz}}}`.
  Transforms body points by `p_world = cg + R(quat) * (p_body - pivot)`. Placing `pivot = (lcg, tcg, kg)`
  in body coordinates places the world centre of gravity directly at `pose.cg`.
- **Rotation signs (right-hand rule).** Positive roll `phi` about `+x` dips `-y` down; restoring
  righting arm is `GZ = cg.y - cb.y` (positive pushes the hull back upright for `phi > 0`).
  Positive pitch `theta` about world `+y` pitches `+x` (bow) down; `mYExtVol = M_y,ext / (rho * g)`
  matches `vol * (cb.x - cg.x) - mYExtVol = 0` (`0` for static float).
- **Heel sweep (`heels`).** Plain `f64` buffer of `H` heel angles in radians. `hydro_mesh_gz_curve`
  returns `H` `MeshGzPoint` structs (`14` `f64` each: `phi, dz, trim, gz, cg.x, cg.y, cg.z,
  pivot.x, pivot.y, pivot.z, qw, qx, qy, qz`).
- **Enclosed-volume safety.** Every equilibrium and stability kernel checks `volTotal > 0` and
  `0 < targetVol < volTotal`; out-of-range targets or inverted meshes set a non-zero `faultBits`.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `hydro_mesh_widen_f32` | GPU adapter | Widens a `Buf[MeshTri[F32], NT]` mesh (from `cad_import` or `hull_cad`) to `Buf[MeshTri[F64], NT]` without host round-trips. |
| `hydro_mesh_eval` | fixed pose, `@grad` | Evaluates `MeshHydroResult` (`vol`, `cb`, `swet`, `awp`, `cf`, `bmT`, `bmL`, `volTotal`) at a fixed `RigidPose[F64]`. Differentiable wrt all triangle vertices and pose (`-d(vol)/d(cg.z) == awp`). |
| `hydro_mesh_eq_1dof` | 1-DOF heave, `@grad` | Solves vertical heave `cg.z` for `vol == targetVol` at fixed orientation via `Solver.converge` (IFT `@grad`). Returns the equilibrium `RigidPose[F64]`. |
| `hydro_mesh_eq_2dof` | 2-DOF heave+trim, `@grad` | Solves coupled heave `dz` and pitch `dth` for `vol == targetVol` and `vol*(cb.x - cg.x) == mYExtVol`. Returns `MeshEqResult` (`pose`, `gz`, `swet`, `bmT`, `bmL`). |
| `hydro_mesh_gz_curve` | stability sweep | Solves coupled free-trim 2-DOF equilibrium across all `H` heel angles in `heels` in parallel. Returns `Buf[MeshGzPoint, H]` (`14` `f64` per heel). |
| `hydro_mesh_stability` | stability summary | Runs the same free-trim `GZ(phi)` sweep and reduces to `MeshStabilitySummary` (`trim0`, `maxGz`, `phiMaxGz`, `avs`, `dynArea`, `gmT0`). |

## Pipeline

1. Obtain a closed outward triangle mesh: directly in `f64` from `hull_cad` (`hull_vbs_watertight_tris_f64`),
   or widen an `f32` mesh from `cad_import` / `hull_vbs_watertight_tris_f32` with `hydro_mesh_widen_f32`.
2. Check the as-drawn hull at its design waterline (`pose` with `cg = pivot = (0, 0, 0)` and identity
   quaternion) using `hydro_mesh_eval`; confirm `volTotal > targetVol > 0`.
3. Float the hull at its real displacement `targetVol = mass / rho` and CG `pivot = (lcg, tcg, kg)`
   with `hydro_mesh_eq_2dof` (or `hydro_mesh_eq_1dof` at fixed trim).
4. Write heel angles (rad) to an `f64` buffer and run `hydro_mesh_gz_curve` (full curve) or
   `hydro_mesh_stability` (IMO intact-stability summary).
5. For shape or pose optimization, call `run_grad` on `hydro_mesh_eval`, `hydro_mesh_eq_1dof`, or
   `hydro_mesh_eq_2dof`; vertex gradients come back in the same `9 * NT` layout as `tris`.

## Worked example

A watertight 12-triangle box barge (`L = 4`, `B = 1`, `D = 1`, `x in [0, 4]`, `y in [-0.5, 0.5]`,
`z in [-0.5, 0.5]`, total enclosed volume `4.0`). At the identity pose (`z = 0` mid-depth),
`vol = 2.0`, `cb = (2.0, 0.0, -0.25)`, `swet = 9.0`, `awp = 4.0`, `bmT = 1/6`, and `bmL = 8/3`.
Carrying `targetVol = 1.0` with `pivot = (2, 0, -0.2)` it floats at draft `0.25` (`dz = +0.25`,
`cg.z = +0.05`) with Scribanti righting arms `GZ(0.1) = 0.015973` and `GZ(0.2) = 0.032816`.
The `@grad` derivative `d(vol)/d(cg.z)` equals `-awp = -4.0`.

```json lamp-example
[
  {"note": "12 outward-CCW triangles of the 4 x 1 x 1 box barge (108 f64 values).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 108}, "save": {"tris": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$tris", "values": [
    0, -0.5, -0.5,  0, 0.5, -0.5,  4, 0.5, -0.5,
    0, -0.5, -0.5,  4, 0.5, -0.5,  4, -0.5, -0.5,
    0, -0.5,  0.5,  4, -0.5, 0.5,  4, 0.5,  0.5,
    0, -0.5,  0.5,  4, 0.5,  0.5,  0, 0.5,  0.5,
    0, -0.5, -0.5,  0, -0.5, 0.5,  0, 0.5,  0.5,
    0, -0.5, -0.5,  0, 0.5,  0.5,  0, 0.5, -0.5,
    4, -0.5, -0.5,  4, 0.5, -0.5,  4, 0.5,  0.5,
    4, -0.5, -0.5,  4, 0.5,  0.5,  4, -0.5, 0.5,
    0, -0.5, -0.5,  4, -0.5, -0.5, 4, -0.5, 0.5,
    0, -0.5, -0.5,  4, -0.5, 0.5,  0, -0.5, 0.5,
    0,  0.5, -0.5,  0, 0.5,  0.5,  4, 0.5,  0.5,
    0,  0.5, -0.5,  4, 0.5,  0.5,  4, 0.5, -0.5]}},

  {"note": "Fixed-pose hydrostatics at identity pose: V, CB, S_wet, A_wp, BM_T, BM_L, V_total.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hydrostatics", "kernel": "hydro_mesh_eval",
                 "inputs": {"tris": "$tris",
                            "pose": {"cg": {"x": 0.0, "y": 0.0, "z": 0.0},
                                     "pivot": {"x": 0.0, "y": 0.0, "z": 0.0},
                                     "quat": {"wx": {"re": 1.0, "im": 0.0}, "yz": {"re": 0.0, "im": 0.0}}}}},
   "expect": {"outputs.out.vol": {"approx": 2.0, "rel": 1e-9},
              "outputs.out.cb.x": {"approx": 2.0, "rel": 1e-9},
              "outputs.out.cb.z": {"approx": -0.25, "rel": 1e-9},
              "outputs.out.swet": {"approx": 9.0, "rel": 1e-9},
              "outputs.out.awp": {"approx": 4.0, "rel": 1e-9},
              "outputs.out.bmT": {"approx": 0.1666667, "rel": 1e-6},
              "outputs.out.bmL": {"approx": 2.6666667, "rel": 1e-6},
              "outputs.out.volTotal": {"approx": 4.0, "rel": 1e-9}}},

  {"note": "Coupled 2-DOF equilibrium at half displacement (targetVol = 1.0 -> rises +0.25 m so cg.z = +0.05).",
   "tool": "run_kernel",
   "arguments": {"bundle": "hydrostatics", "kernel": "hydro_mesh_eq_2dof",
                 "inputs": {"tris": "$tris",
                            "pose0": {"cg": {"x": 2.0, "y": 0.0, "z": -0.2},
                                      "pivot": {"x": 2.0, "y": 0.0, "z": -0.2},
                                      "quat": {"wx": {"re": 1.0, "im": 0.0}, "yz": {"re": 0.0, "im": 0.0}}},
                            "targetVol": 1.0, "mYExtVol": 0.0}},
   "expect": {"faultBits": 0,
              "outputs.out.pose.cg.z": {"approx": 0.05, "rel": 1e-9},
              "outputs.out.gz": {"approx": 0.0, "abs": 1e-9}}},

  {"note": "Free-trim GZ curve at 0, 0.1 and 0.2 rad (14 f64 per MeshGzPoint).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"heels": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$heels", "values": [0.0, 0.1, 0.2]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 42}, "save": {"curve": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hydrostatics", "kernel": "hydro_mesh_gz_curve",
                 "inputs": {"tris": "$tris",
                            "basePose": {"cg": {"x": 2.0, "y": 0.0, "z": -0.2},
                                         "pivot": {"x": 2.0, "y": 0.0, "z": -0.2},
                                         "quat": {"wx": {"re": 1.0, "im": 0.0}, "yz": {"re": 0.0, "im": 0.0}}},
                            "heels": "$heels", "targetVol": 1.0},
                 "out": {"out": "$curve"}},
   "expect": {"faultBits": 0}},
  {"note": "Stride is 14: [phi, dz, trim, gz, pose(10)]. Check dz at 0 rad and Scribanti GZ at 0.1 and 0.2 rad.",
   "tool": "read_buffer", "arguments": {"id": "$curve"},
   "expect": {"values.1": {"approx": 0.25, "rel": 1e-9},
              "values.17": {"approx": 0.015973, "rel": 1e-3},
              "values.31": {"approx": 0.032816, "rel": 1e-3}}},

  {"note": "Single-call stability summary over the same heel grid.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hydrostatics", "kernel": "hydro_mesh_stability",
                 "inputs": {"tris": "$tris",
                            "basePose": {"cg": {"x": 2.0, "y": 0.0, "z": -0.2},
                                         "pivot": {"x": 2.0, "y": 0.0, "z": -0.2},
                                         "quat": {"wx": {"re": 1.0, "im": 0.0}, "yz": {"re": 0.0, "im": 0.0}}},
                            "heels": "$heels", "targetVol": 1.0}},
   "expect": {"faultBits": 0,
              "outputs.out.gmT0": {"approx": 0.1583333, "rel": 1e-4},
              "outputs.out.maxGz": {"approx": 0.032816, "rel": 1e-3}}},

  {"note": "Gradient of submerged volume wrt pose: d(vol)/d(cg.z) == -A_wp == -4.0.",
   "tool": "run_grad",
   "arguments": {"bundle": "hydrostatics", "kernel": "hydro_mesh_eval",
                 "inputs": {"tris": "$tris",
                            "pose": {"cg": {"x": 0.0, "y": 0.0, "z": 0.0},
                                     "pivot": {"x": 0.0, "y": 0.0, "z": 0.0},
                                     "quat": {"wx": {"re": 1.0, "im": 0.0}, "yz": {"re": 0.0, "im": 0.0}}}},
                 "cotangents": {"dOut": {"vol": 1.0, "cb": {"x": 0.0, "y": 0.0, "z": 0.0},
                                         "swet": 0.0, "awp": 0.0, "cf": {"re": 0.0, "im": 0.0},
                                         "bmT": 0.0, "bmL": 0.0, "volTotal": 0.0}}},
   "expect": {"gradOutputs.out_pose.cg.z": {"approx": -4.0, "rel": 1e-9}}}
]
```

## Viewing results

- GZ curve: `open_view_plot(series=[{name: 'GZ', x: <heels>, y: <stride-14 offset 3 from curve>}], x_label='heel (rad)', y_label='GZ (m)')`.
- Hydrostatic table across drafts: sweep `pose.cg.z` with `hydro_mesh_eval` in `run_batch` and plot
  `vol`, `swet`, `awp`, `bmT`, and `bmL` against draft.
- 3D geometry: display the exact same triangle mesh (`f32` copy) with `open_view_mesh`.

## Pitfalls

- **Negative `volTotal` or non-zero `faultBits`** means the mesh has inward/inverted triangle winding,
  is open/un-capped (missing deck or transom cap), or `targetVol` is outside `(0, volTotal)`.
  Always check `volTotal > targetVol > 0` and `faultBits == 0`.
- **Pivot vs. origin.** `pose.pivot` is the body-frame CG `(lcg, tcg, kg)` in the same coordinate
  system as the mesh vertices (not measured from the keel unless the keel sits at `z = 0`). To start
  an equilibrium solve at the as-drawn waterline, set `pose0.cg = pose0.pivot`.
- **Unreadable struct output buffer.** `hydro_mesh_gz_curve` returns `Buf[MeshGzPoint, H]`; pass a
  pre-allocated `f64` buffer of length `14 * H` via `out` so `read_buffer` can read all 14 fields
  per heel point directly.
- **`f32` meshes from `cad_import` / `hull_cad`.** Do not pass an `f32` triangle buffer directly
  into `hydro_mesh_eval`: widen it on GPU with `hydro_mesh_widen_f32` (or generate `f64` directly
  with `hull_vbs_watertight_tris_f64`).
- **Compare like with like.** Before comparing wave drag between two candidate hulls, confirm with
  `hydro_mesh_eq_2dof` that they float at the same displacement and `LCG`.
