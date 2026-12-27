---
title: HullWave Free-Surface Time Stepping and Hull Forces
category: Hydrodynamics & Potential Flow
summary: Free-surface rates, Laplace right-hand side, waterplane fill and Bernoulli hull forces for nonlinear potential-flow time stepping around an SDF-brick hull; pairs with the hullwave Laplace solver.
---

# HullWave Free-Surface Time Stepping and Hull Forces (`hullwave_rk4`)

Supplies the four pieces that turn the `hullwave` Laplace solver into a time-domain wave solver:
the right-hand side for the Laplace solve, the time derivatives of the free surface, a fill that
gives the surface fields usable values inside the hull's waterline, and the pressure force on the
hull. The model is nonlinear potential flow with a single-valued free surface (the Zakharov form:
the unknowns are the surface elevation `eta` and the potential on the surface `phiS`). There is no
viscosity and no wave breaking.

The bundle has no time-stepping kernel. One Runge-Kutta stage is a fixed sequence of kernel calls
from this bundle and from `hullwave`, and the Runge-Kutta combination itself is host arithmetic.
For a steady state without time stepping use `hullwave_steady`, which reuses these kernels. For
incident waves and free body motion see `hullwave_coupled`. For steady wave drag in one call use
`hullwave_grad`.

## Conventions

- **Grid, indices, hull brick, `pose`, `dims`.** As in the `hullwave` guide: `z` up, still water at
  `z = 0`, depth `h`, volume index `(ix*ny + iy)*nz + iz`, surface index `ix*ny + iy`,
  `dims = [nx, [ny, nz]]`. Here `dims2 = [nx, ny]`. SI units throughout.
- **Moving frame.** The grid travels along `+x` at speed `uFrame` (m/s). `uBody` is the hull's
  velocity and `omega` its angular velocity (rad/s) about the point `xG`, all in earth-fixed axes:
  a hull point `p` moves at `uBody + omega x (p - xG)`. A hull held in the moving grid has
  `uBody = (uFrame, 0, 0)`. The bow points toward `+x`.
- **Free-surface rates.** `hw_fs_rhs_*` returns three numbers per surface node:
  `(d eta/dt, d phiS/dt, w)`, where `w` is the vertical water velocity at the surface (m/s).
- **Sponge.** `nu` (1/s, per surface node) pulls `eta` toward `etaT` and `phiS` toward `phiT` to
  absorb waves near the tank walls. Zero `nu` means no absorption. The reference runs use
  `nu = 4 * r^3`, with `r` rising from 0 to 1 across the last 1.2 m before each wall, and zero
  targets for calm water.
- **`upwind`.** Coefficient of a fourth-difference dissipation term. The reference runs use 1.
  Zero switches it off.
- **Stencil buffers.** `sxIdx` (`i32`, `5*nx`) lists for each `ix` the five `x` indices its
  horizontal stencil reads; `sxD1` (`5*nx`) are the weights of `d/dx`; `sxD4` (`5*nx`) are the
  weights of the dissipation term. `syIdx`, `syD1`, `syD4` are the same for `y` with `5*ny`
  entries. The reference builder takes neighbours `ix-2 .. ix+2`, reflects indices that fall
  outside the grid about the wall node, and uses 5-point finite-difference weights on those
  positions. For uniform spacing `d` that is `sxD1 = [1, -8, 0, 8, -1] / (12 d)` and
  `sxD4 = [1, -4, 6, -4, 1] / (12 d)` at every node.
- **`wSig0..wSig4`.** Weights of the one-sided 5-point derivative `d/d sig` at the surface, applied
  to `phiS` and then the four nodes below it (`iz = nz-2 .. nz-5`). For uniform spacing `ds` they
  are `[25/12, -4, 3, -4/3, 1/4] / ds`. They are used only in columns where those four nodes are
  all active; otherwise the kernel falls back to a 3-point or 2-point difference built from `sig`.
- **`HwWaterplaneNode`** (output of the fill, input `wp` of `hw_fs_rhs_*`), five slots per surface
  node: `eta`, `phiS`, `layer` (an `i32`), `nh.re`, `nh.im`. In `f32` it is 20 bytes; in `f64` it is
  40 bytes with `layer` in the first 4 bytes of the third slot. `layer` is 0 on open water, 1, 2, 3
  on the first three rings of nodes inside the hull's waterline (counted inward from the water),
  and 99 deeper inside. `eta` and `phiS` are unchanged on open water, extended inward from the
  water on rings 1-3, and smoothed on the 99 nodes. `nh` is the horizontal unit direction pointing
  away from the hull.
- **`HwForceBreakdown`** is returned inline: `force` (N) and `moment` about `xG` (N m) on the hull,
  then `fxHydro`, `fxSteady`, `fxUnsteady` (the hydrostatic, velocity and `d phi/dt` parts of
  `force.x`) and `fzHydro` (hydrostatic part of `force.z`, the buoyancy). Wave resistance of a
  hull moving toward `+x` is `-force.x`.
- **Pressure.** `p = -rho * (dPhiDt - uFrame * phi_x + |grad phi|^2 / 2 + grav * z)` at the
  nearest hull point of each cut cell, with the normal component of `grad phi` replaced by the
  hull's own normal velocity. The force is the sum of `-p * hullS`.
- **Precision.** The reference pipeline runs the `_f32` kernels with `hw1_cutcell_solve_f32`; the
  `_f64` twins are for checks against exact values. Use one precision for a whole chain.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `hw_fs_waterplane_fill_f32` | stage step 1 | For a hull that pierces the surface. Samples the hull SDF at each surface node at height `etaIn`, marks the nodes inside the hull, and replaces `eta` and `phiS` there by values extended from the surrounding water (three rings, then 16 smoothing sweeps for anything deeper). Returns `HwWaterplaneNode` per surface node. |
| `hw_fs_waterplane_fill_f64` | stage step 1 | `f64` twin of `hw_fs_waterplane_fill_f32`. |
| `hw1_cutcell_rhs_f32` | stage step 3 | Right-hand side of the Laplace system from the assemble output `cutData`: `dex * phiD` at the nodes just below the surface (`phiD` is the surface potential), minus `V . hullS` in cells cut by the hull (`V` from `uBody`, `omega`, `xG`). Returns `N` values, zero at inactive nodes. Its sum is the net volume flux the hull pushes into the water. |
| `hw1_cutcell_rhs_f64` | stage step 3 | `f64` twin of `hw1_cutcell_rhs_f32`. |
| `hw_fs_rhs_f32` | stage step 5 | Time derivatives of the surface from the solved `phi`: returns `(d eta/dt, d phiS/dt, w)` per surface node. Computed on open-water nodes; the two rates are extended onto rings 1-3 and are zero on layer 99. Reads `phi` only below the top plane; the surface value comes from `wp`. |
| `hw_fs_rhs_f64` | stage step 5 | `f64` twin of `hw_fs_rhs_f32`. |
| `hw1_cutcell_forces_f32` | forces | Integrates the Bernoulli pressure over the hull using `phi`, its time derivative `dPhiDt`, the surface fields and `cutData`. Returns one `HwForceBreakdown`. With `phi = 0` and `dPhiDt = 0` it is the hydrostatic force. |
| `hw1_cutcell_forces_f64` | forces | `f64` twin of `hw1_cutcell_forces_f32`. |

## Pipeline

One stage evaluation takes the current `eta`, `phiS`, hull `pose` and speeds, and returns the
rates. All `hw1_cutcell_assemble`, `hw_mg_coarsen` and `hw1_cutcell_solve` calls are in `hullwave`.

1. `hw_fs_waterplane_fill_*` gives `wp`. Take the filled `eta` and `phiS` out of `wp` (slots 0 and
   1 of each node) and use those from here on. With no hull at the surface, skip the kernel and
   write `wp` yourself as flat floats, `[eta, phiS, 0, 0, 0]` per node.
2. `hw1_cutcell_assemble_*` on the filled `eta`, then the repack and four `hw_mg_coarsen_*` calls
   described in the `hullwave` guide.
3. `hw1_cutcell_rhs_*` with `phiD` = filled `phiS` and the hull velocity.
4. `hw1_cutcell_solve_*`, starting from the previous stage's `phi`. Reference settings:
   `tol = 2e-7`, `maxIt = 30`, `useCross = 1`.
5. `hw_fs_rhs_*` gives the rates.
6. Optional, usually on the first stage only: `hw1_cutcell_forces_*`. `dPhiDt` is the change of
   `phi` at each node since the first stage of the previous step, divided by the time step, with
   the top-plane entries of both `phi` buffers set to `phiS`. For a steady flow pass zeros.
7. On the host, combine as classical fourth-order Runge-Kutta. Stages 2, 3 and 4 are evaluated at
   `eta0 + dt/2 * k1`, `eta0 + dt/2 * k2`, `eta0 + dt * k3` (same for `phiS`), and the step is
   `eta0 + dt/6 * (k1 + 2 k2 + 2 k3 + k4)`. The reference Wigley run uses `dt = 0.015` s on a 40 mm
   grid and raises the speed smoothly over the first second.

Steps 1 and 5 return interleaved buffers, and step 2 needs plain `eta`. The reference drivers split
them in host code. Through MCP, compile this helper once with
`compile_lay(bundle='hwtake', source=...)` (compiled and run in Lam Studio; replace `F32`/`f32` by
`F64`/`f64` for the `f64` kernels). `fieldShape` is a zero `i32` buffer of length `nx*ny`. Use
`stride = 5` with `field = 0` or `1` on `wp`, and `stride = 3` with `field = 0`, `1`, `2` on a
rates buffer.

```
package guide.hwtake

kernel def hw_take_field_f32[NS, NF](src: Buf[F32, NS], fieldShape: Buf[I32, NF], stride: I32, field: I32): Buf[F32, NF] = {
  View.map(0 until NF, fieldShape) { (i, s) => src(i * stride + field) }.toBuf
}
```

## Worked example

The same piston as the `hullwave` example, on a 3 x 3 x 6 grid: a tank 2 m by 2 m and 1 m deep, a
flat surface, and a horizontal plate filling the tank below `z = -0.8` that moves up at
`W = 0.4` m/s. The exact potential is `phi = W * z`, a uniform upward velocity `W`.

Expected values, all exact:

- The right-hand side sums to `-W * area = -1.6` m^3/s over 54 nodes (mean `-0.029630`), in the
  nine cells on the plate.
- The surface rises at the piston speed: `d eta/dt = w = 0.4`. With `eta = 0` and no horizontal
  flow, `d phiS/dt = w^2 / 2 = 0.08`.
- `fzHydro` is minus the weight of the water above the plate:
  `-1000 * 9.81 * 0.8 * 4 = -31392` N. With `dPhiDt = 0` the velocity term adds
  `rho * W^2 / 2 * area = +320` N, so `force.z = -31072` N. The plate is horizontal, so `force.x`
  is 0.

The example runs all four kernels of this bundle and `hw1_cutcell_assemble_f64`. It does not run
the Laplace solve: steps 2 and 4 of the pipeline (repack, coarsen, solve) are shown in the
`hullwave` guide's example, and here the known solution `phi = W * z` is written into the buffer
instead. It also does no time step.

```json lamp-example
[
  {"note": "Grid: 3 x 3 x 6 nodes, x and y = 0, 1, 2 m, depth h = 1 m, sigma spacing 0.2.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"x": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$x", "values": [0.0, 1.0, 2.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"y": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$y", "values": [0.0, 1.0, 2.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 6}, "save": {"sig": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$sig", "values": [-1.0, -0.8, -0.6, -0.4, -0.2, 0.0]}},
  {"note": "Surface state: flat and at rest. `calm` is a zero surface field reused for nu, etaT and phiT.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"eta": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"phiS": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"calm": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 54}, "save": {"gridShape": "id"}},

  {"note": "Plate brick: 2 x 2 x 1 coarse grid of -1 centred on z = -1.8, no fine blocks. Its top face is z = -0.8.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 1}, "save": {"pool": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1}, "save": {"slots": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$slots", "values": [-1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 48}, "save": {"coarse": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$coarse", "values": [
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]}},

  {"note": "Stage step 1: waterplane fill. Output pre-allocated as flat f64 (5 per node) so it can be read.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 45}, "save": {"wp": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave_rk4", "kernel": "hw_fs_waterplane_fill_f64",
                 "inputs": {"etaIn": "$eta", "phiSIn": "$phiS", "x": "$x", "y": "$y", "dims2": [3, 3],
                            "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
                            "brickDims": {"nx": 1, "ny": 1, "nz": 1, "blockSize": 8, "bdx": 1, "bdy": 1, "bdz": 1,
                                          "cnx": 2, "cny": 2, "cnz": 1, "symAxis": -1},
                            "brickGeom": {"fineOrigin": {"x": -10.0, "y": -10.0, "z": -1.8},
                                          "fineSpacing": {"x": 1.0, "y": 1.0, "z": 1.0},
                                          "coarseOrigin": {"x": -10.0, "y": -10.0, "z": -1.8},
                                          "coarseSpacing": {"x": 20.0, "y": 20.0, "z": 1.0},
                                          "symValue": 0.0},
                            "pose": {"cg": {"x": 0.0, "y": 0.0, "z": 0.0}, "pivot": {"x": 0.0, "y": 0.0, "z": 0.0},
                                     "quat": {"wx": {"re": 1.0, "im": 0.0}, "yz": {"re": 0.0, "im": 0.0}},
                                     "demihullOffset": 0.0}},
                 "out": {"out": "$wp"}},
   "expect": {"faultBits": 0}},
  {"note": "Centre node: eta, phiS, layer, nh. The plate is fully submerged, so the layer slot is 0 (open water).",
   "tool": "read_buffer", "arguments": {"id": "$wp", "element_offset": 20, "count": 5},
   "expect": {"values.0": 0, "values.1": 0, "values.2": 0}},

  {"note": "Stage step 2: assemble on the same grid and brick (hullwave bundle).",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave", "kernel": "hw1_cutcell_assemble_f64",
                 "inputs": {"x": "$x", "y": "$y", "sig": "$sig", "eta": "$eta", "gridShape": "$gridShape",
                            "h": 1.0, "dims": [3, [3, 6]],
                            "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
                            "brickDims": {"nx": 1, "ny": 1, "nz": 1, "blockSize": 8, "bdx": 1, "bdy": 1, "bdz": 1,
                                          "cnx": 2, "cny": 2, "cnz": 1, "symAxis": -1},
                            "brickGeom": {"fineOrigin": {"x": -10.0, "y": -10.0, "z": -1.8},
                                          "fineSpacing": {"x": 1.0, "y": 1.0, "z": 1.0},
                                          "coarseOrigin": {"x": -10.0, "y": -10.0, "z": -1.8},
                                          "coarseSpacing": {"x": 20.0, "y": 20.0, "z": 1.0},
                                          "symValue": 0.0},
                            "pose": {"cg": {"x": 0.0, "y": 0.0, "z": 0.0}, "pivot": {"x": 0.0, "y": 0.0, "z": 0.0},
                                     "quat": {"wx": {"re": 1.0, "im": 0.0}, "yz": {"re": 0.0, "im": 0.0}},
                                     "demihullOffset": 0.0}}},
   "save": {"cut": "outputs.out"}, "expect": {"faultBits": 0}},

  {"note": "Stage step 3: right-hand side for the plate moving up at 0.4 m/s.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_rk4", "kernel": "hw1_cutcell_rhs_f64",
                 "inputs": {"cutData": "$cut", "phiD": "$phiS",
                            "uBody": {"x": 0.0, "y": 0.0, "z": 0.4},
                            "omega": {"x": 0.0, "y": 0.0, "z": 0.0},
                            "xG": {"x": 0.0, "y": 0.0, "z": 0.0},
                            "dims": [3, [3, 6]], "useCross": 0}},
   "save": {"rhs": "outputs.out"}, "expect": {"faultBits": 0}},
  {"note": "Sum = -W * area = -1.6 m^3/s over 54 nodes; only the 9 plate cells are non-zero.",
   "tool": "buffer_stats", "arguments": {"id": "$rhs"},
   "expect": {"mean": {"approx": -0.02962962963, "rel": 1e-8}, "nonzeroCount": 9}},

  {"note": "Stage step 4 stand-in: the exact solution phi = 0.4 * z, per column bottom to top (0 inside the plate and on the top plane).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 54}, "save": {"phi": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$phi", "values": [
    0, -0.32, -0.24, -0.16, -0.08, 0,   0, -0.32, -0.24, -0.16, -0.08, 0,   0, -0.32, -0.24, -0.16, -0.08, 0,
    0, -0.32, -0.24, -0.16, -0.08, 0,   0, -0.32, -0.24, -0.16, -0.08, 0,   0, -0.32, -0.24, -0.16, -0.08, 0,
    0, -0.32, -0.24, -0.16, -0.08, 0,   0, -0.32, -0.24, -0.16, -0.08, 0,   0, -0.32, -0.24, -0.16, -0.08, 0]}},

  {"note": "Horizontal stencils for 3 nodes at spacing 1 m, reflected at the walls. x and y share them here.",
   "tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 15}, "save": {"sIdx": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$sIdx", "values": [2, 1, 0, 1, 2,   1, 0, 1, 2, 1,   0, 1, 2, 1, 0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 15}, "save": {"sD1": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$sD1", "values": [
    0.08333333333333333, -0.6666666666666666, 0, 0.6666666666666666, -0.08333333333333333,
    0.08333333333333333, -0.6666666666666666, 0, 0.6666666666666666, -0.08333333333333333,
    0.08333333333333333, -0.6666666666666666, 0, 0.6666666666666666, -0.08333333333333333]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 15}, "save": {"sD4": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$sD4", "values": [
    0.08333333333333333, -0.3333333333333333, 0.5, -0.3333333333333333, 0.08333333333333333,
    0.08333333333333333, -0.3333333333333333, 0.5, -0.3333333333333333, 0.08333333333333333,
    0.08333333333333333, -0.3333333333333333, 0.5, -0.3333333333333333, 0.08333333333333333]}},

  {"note": "Stage step 5: free-surface rates. wSig = [25/12, -4, 3, -4/3, 1/4] / 0.2. Output pre-allocated flat (3 per node).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 27}, "save": {"rates": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave_rk4", "kernel": "hw_fs_rhs_f64",
                 "inputs": {"phi": "$phi", "cutData": "$cut", "wp": "$wp",
                            "nu": "$calm", "etaT": "$calm", "phiT": "$calm",
                            "x": "$x", "y": "$y", "sig": "$sig",
                            "sxIdx": "$sIdx", "sxD1": "$sD1", "sxD4": "$sD4",
                            "syIdx": "$sIdx", "syD1": "$sD1", "syD4": "$sD4",
                            "wSig0": 10.416666666666666, "wSig1": -20.0, "wSig2": 15.0,
                            "wSig3": -6.666666666666667, "wSig4": 1.25,
                            "h": 1.0, "grav": 9.81, "uFrame": 0.0, "upwind": 1.0, "dims": [3, [3, 6]]},
                 "out": {"out": "$rates"}},
   "expect": {"faultBits": 0}},
  {"note": "Centre node: d eta/dt = W, d phiS/dt = W^2 / 2, w = W.",
   "tool": "read_buffer", "arguments": {"id": "$rates", "element_offset": 12, "count": 3},
   "expect": {"values.0": {"approx": 0.4, "rel": 1e-9},
              "values.1": {"approx": 0.08, "rel": 1e-9},
              "values.2": {"approx": 0.4, "rel": 1e-9}}},

  {"note": "Force on the plate with dPhiDt = 0: water weight above it plus the velocity term.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 54}, "save": {"dPhiDt": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave_rk4", "kernel": "hw1_cutcell_forces_f64",
                 "inputs": {"phi": "$phi", "dPhiDt": "$dPhiDt", "cutData": "$cut", "phiS": "$phiS", "eta": "$eta",
                            "x": "$x", "y": "$y", "sig": "$sig",
                            "h": 1.0, "rho": 1000.0, "grav": 9.81, "uFrame": 0.0,
                            "uBody": {"x": 0.0, "y": 0.0, "z": 0.4},
                            "omega": {"x": 0.0, "y": 0.0, "z": 0.0},
                            "xG": {"x": 0.0, "y": 0.0, "z": 0.0},
                            "dims": [3, [3, 6]]}},
   "expect": {"faultBits": 0,
              "outputs.out.fzHydro": {"approx": -31392.0, "rel": 1e-9},
              "outputs.out.force.z": {"approx": -31072.0, "rel": 1e-9},
              "outputs.out.force.x": {"approx": 0.0, "abs": 1e-6}}}
]
```

## Viewing results

- Surface elevation or a rate: `open_view_field(buffer=<eta>, dims=[nx, ny], layout='xyz')`.
  `layout='xyz'` is required, because these buffers store `y` fastest. Only plain buffers can be
  viewed, so split `wp` or the rates with the helper above first.
- Potential: `open_view_field(buffer=<phi>, dims=[nx, ny, nz], layout='xyz', mode='slice2d')`.
- Resistance history: collect `-force.x` after each step and call
  `open_view_plot(series=[{name: 'R', x: <times>, y: <values>}], x_label='t (s)', y_label='R (N)')`.

## Pitfalls

- **`wp` mixes an integer with floats.** Passed a flat float buffer through `out`, `eta`, `phiS` and
  `nh` read correctly, but the `layer` slot shows the integer's bits as a float: 0 for open water
  and a number near `1e-45` (`f32`) or `1e-323` (`f64`) for anything else. To read layer codes,
  pass an `i32` buffer instead (5 values per node for `_f32`, 10 for `_f64`) and read index
  `5n + 2` or `10n + 4`.
- **Raw `eta` inside the hull.** The fill samples the hull at height `etaIn`, and the assemble and
  force kernels need the filled `eta`, not the raw one. Feed step 2 from `wp`, and keep `eta`
  inside the waterline sensible between stages. The steady driver runs the fill twice in a row,
  feeding the first result back in.
- **`phi` on the top plane is 0** in the solver's output. `hw_fs_rhs_*` and
  `hw1_cutcell_forces_*` take the surface value from `wp` and `phiS`, so they do not need it
  patched; a `dPhiDt` built by differencing `phi` does.
- **Non-converged solves.** `faultBits = 16` from `hw1_cutcell_solve_*` means the stage used an
  unconverged `phi`. The four kernels here do not iterate and returned `faultBits = 0` in every run
  made for this guide.
- **`uBody` and `uFrame` are separate.** For a hull towed at `U`, set both `uFrame = U` and
  `uBody = (U, 0, 0)`, in `hw1_cutcell_rhs_*` and in `hw1_cutcell_forces_*`.
- **Two-dimensional problems.** Use 3 nodes in `y`, not 1: a single row has zero cell width and
  assembles with no active nodes, and the reflected 5-point stencil needs 3 nodes.
- **Shallow columns.** Where fewer than four active nodes lie under the surface (next to the hull,
  or with `nz < 5`), `w` drops to a lower-order difference and `wSig` is ignored.
- **Force accuracy follows grid resolution.** Hydrostatic `fzHydro / (rho * grav)` reproduced a
  Wigley hull's displaced volume to 0.5% on an 81 x 33 x 17 grid, but was 13% low for a sphere one
  cell in radius.
