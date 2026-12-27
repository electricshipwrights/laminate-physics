---
title: 3D Volume-of-Fluid Interface Advection
category: 2-Phase & Viscous CFD
summary: Moves a water volume fraction through a prescribed velocity field on a 3D grid with geometric PLIC, plus a differentiable cut-cell VOF transport around an SDF body that returns water volume.
---

# 3D Volume-of-Fluid Interface Advection (`vof3d`)

Advects a volume fraction `alpha` (1 = water, 0 = air) through a velocity field that you supply.
Nothing here solves for the flow: there is no pressure, gravity or momentum equation. Use it to
test how sharply and how conservatively an interface is carried (the standard benchmark is the 3D
LeVeque swirling sphere), or to differentiate a transported water volume with respect to a body
shape. For a real two-phase flow, where the velocity is computed, use `interfoam`.

There are two independent parts. The periodic-grid kernels (`vof4_plic_*`, and the older
`vof1`/`vof2` pair) work on one `f32` cell buffer. `vof3_evolve_two_level_f64` is a separate `f64`
kernel with its own inputs, a closed box, an immersed SDF body and a gradient.

## Conventions

- **Grid and cell order.** `dims` is the nested value `[nx, [ny, nz]]`. Cell `(ix, iy, iz)` is at
  flat index `(ix*ny + iy)*nz + iz`: `z` varies fastest, `x` slowest. The cell count `N = nx*ny*nz`
  is taken from the buffer length. A dimension of 1 is allowed.
- **Cell buffer (`grid` in `vof1`, `vof2`, `vof4`).** 7 `f32` per cell, in this order:
  `alpha, theta, rPlus, rMinus, phi0.x, phi0.y, phi0.z`. Allocate
  `alloc_buffer(dtype='f32', length=7*N)`.
  - `alpha`: water volume fraction, 0 to 1.
  - `theta`: time phase in radians. The velocity used in a step is `cos(theta) * phi0`, and every
    step adds `dTheta` to `theta`. Set `theta = 0` and `dTheta = 0` for a steady field.
  - `rPlus`, `rMinus`: scratch written by `vof1_mules_limiters` and read by `vof2_mules_advance`.
    Start them at 0. The PLIC kernels ignore them.
  - `phi0`: velocity through the cell's `+x`, `+y` and `+z` faces (the face shared with the next
    cell along that axis), not the velocity at the cell centre. Positive `phi0.x` carries water
    toward larger `ix`. For volume to be conserved the six face values of every cell must sum to
    zero net outflow.
- **These grids are periodic** in all three directions. Water leaving one side enters the other.
- **`cfg`** is `[{"re": dtDx, "im": dTheta}, [{"re": wVl, "im": cWeller}, {"re": iso3d, "im": wCicsam}]]`.
  - `dtDx` is `dt / dx`, so `dtDx * cos(theta) * phi0` is the face Courant number (cells crossed
    per step). With `phi0` in m/s, `dtDx` is in s/m.
  - `dTheta` is the phase added per step, in radians. A flow that reverses at half time and
    returns the shape to its start after `n` steps uses `dTheta = pi/n` and starts every cell at
    `theta = dTheta/2`.
  - The four scheme weights are read only by `vof1`/`vof2`: upwind `(0, 0, 0, 0)`, van Leer
    `(1, 0, 0, 0)`, Weller 1D `(1, 1.2, 0, 0)`, Weller 3D `(1, 1.2, 1, 0)`, CICSAM `(0, 0, 1, 1)`.
    Pass zeros to the PLIC kernels.
- **Courant limit.** The validated benchmark setting is a maximum face Courant number of 0.6.
  The PLIC kernels move water at most one cell per step: a Courant number above 1 is cut to 1
  without an error or a fault bit.
- **JSON shapes.** Tuples can be written as nested arrays, as above. `Complex` and `Vec3` values
  must be objects (`{"re": .., "im": ..}`, `{"x": .., "y": .., "z": ..}`); an array there fails with
  `Expected object for 'Complex'`.
- **`vof3_evolve_two_level_f64` inputs.** Everything is `f64`, lengths in metres, time in seconds.
  - `pts`: cell-centre coordinates, 3 `f64` per cell, in the cell order above. `vel`: cell-centre
    velocity in m/s, 3 `f64` per cell. Allocate both as `alloc_buffer(dtype='f64', length=3*N)`
    (`write_buffer` cannot write a `vec3f64` buffer).
  - `alpha0`: starting volume fraction, `f64`, length `N`.
  - `bcTag`: `i32`, length `N`. `0` fluid, `1` wall, `2` atmosphere, `3` open outlet, `4` inlet.
    Tags 0, 3 and 4 are part of the fluid domain; tags 1 and 2 are excluded from it.
  - `dx`, `dt`, `steps`: cell size, time step and number of steps. `diff` is a diffusion
    coefficient for `alpha` in m^2/s (0 for none). `cAlphaSmooth` scales interface compression
    (0 turns it off; the tests use 0.85 to 1).
  - The box is not periodic: everything outside the grid counts as wall.
  - The body is a two-level SDF brick: `pool` (`f64`), `slots` (`i32`), `coarse` (`f64`),
    `brickDims`, `brickGeom`, `pose`, `epsSdf`. Signed distance `phi` is positive in the fluid and
    negative inside the body. `chi` is the solid fraction of a cell, a smooth step from 0 at
    `phi = +epsSdf` to 1 at `phi = -epsSdf`.
  - The result is the water volume in open fluid, `sum(dx^3 * alpha * (1 - chi))` over fluid-domain
    cells, in m^3.
- **Brick layout.** `coarse` holds `(cnx+2)*(cny+2)*(cnz+2)` quadratic B-spline coefficients at
  index `(px*(cny+2) + py)*(cnz+2) + pz`; coefficient `px` sits at
  `x = coarseOrigin.x + (px - 1)*coarseSpacing.x`, and likewise in `y` and `z`. A distance field
  that is linear in space is reproduced exactly when each coefficient is the field value at its
  own position. `blockSize = 0` switches the fine level off (then `pool` and `slots` are unused but
  must still be passed). `symAxis` 0, 1 or 2 mirrors the body about the plane at `symValue` on that
  axis; `-1` means no mirror. In `pose`, `quat` is `{"wx": {"re": w, "im": x}, "yz": {"re": y,
  "im": z}}` and a grid point `p` is looked up in the brick at `pivot + R^T (p - cg)`.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `vof4_plic_xyz` | preferred advection | One time step of geometric PLIC advection, sweeping `x` then `y` then `z`. Reconstructs a plane interface in each cut cell and moves the exact volume behind it; adds `dTheta` to `theta`. Alternate with `vof4_plic_zyx`. Inputs `grid`, `dims`, `cfg`; returns the new cell buffer. |
| `vof4_plic_zyx` | preferred advection | The same step with the sweep order reversed (`z`, `y`, `x`). Running `xyz` and `zyx` on alternate steps cancels the splitting error to second order. |
| `vof3_evolve_two_level_f64` | differentiable, `@grad` | Runs `steps` explicit steps of upwind advection, optional interface compression and diffusion in a closed box around an SDF body, and returns the water volume in open fluid. `run_grad` gives the gradient of that volume with respect to `alpha0`, `vel`, `dx`, `dt`, `diff`, `cAlphaSmooth`, `pts`, and the body (`pool`, `coarse`, `brickGeom`, `pose`, `epsSdf`). Use it only when you need that gradient. |
| `vof1_mules_limiters` | legacy | First pass of the algebraic MULES scheme: writes the limiters `rPlus`, `rMinus` into the cells. Superseded by `vof4_plic_xyz` + `vof4_plic_zyx`, which are about ten times more accurate on the benchmark. |
| `vof2_mules_advance` | legacy | Second pass of MULES: advances `alpha` and `theta` using the limiters from `vof1_mules_limiters`. Must follow it in the same step. Superseded by the PLIC pair. |

## Pipeline

Periodic-grid advection:

1. Allocate the cell buffer (`f32`, `7*N`) and write `alpha`, `theta` and the face velocities
   `phi0` for every cell.
2. Each time step is one kernel call: `vof4_plic_xyz` on odd steps, `vof4_plic_zyx` on even steps,
   with the same `dims` and `cfg`. Put several steps in one `run_batch`.
3. Pass `"out": {"out": <grid id>}` so the result goes back into your `f32` buffer, which
   `read_buffer` can read. Naming the input buffer as the output is safe: the kernel reads the old
   contents and the new contents replace them when it finishes.
4. Read `alpha` as every 7th value starting at 0.

Differentiable water volume:

1. Write `pts`, `bcTag`, `alpha0` and `vel`, and provide the brick. `load_sdf_brick` returns `f32`
   `pool` and `coarse` buffers, which this `f64` kernel rejects, so make `f64` copies first.
2. `run_kernel` gives the volume; `run_grad` with `"cotangents": {"dOut": 1.0}` gives the gradients
   as `gradOutputs.out_<input name>` (buffer ids for buffer inputs, numbers for scalars).

## Worked example

First part: a slab of water two cells thick (`ix` = 2 and 3) on an 8-cell periodic line, in a
uniform flow along `+x` whose strength follows `cos(theta)`. With `dTheta = pi/4` and
`theta = pi/8` at the start, the four steps have Courant numbers `0.5*cos(pi/8)`, `0.5*cos(3pi/8)`
and then the same two with the sign reversed. After two steps the slab has moved
`0.5*(0.92388 + 0.38268) = 0.65328` cells, so cell 2 holds `1 - 0.65328`, cell 3 is full and cell
4 holds `0.65328`. After four steps the flow has reversed and the slab is back where it began.

Second part: a closed row of 8 cells of side 0.1 m, all water, at rest. The body's surface is the
plane `x = 0.4` with solid on the low side, so cells 0 to 3 are solid and cells 4 to 7 are open:
the water volume is `4 * 0.1^3 = 0.004` m^3. Its gradient with respect to `dx` is
`3 * 0.1^2 * 4 = 0.12`, and with respect to each cell's `alpha0` it is that cell's open volume:
0 in the solid, `0.001` in the fluid.

```json lamp-example
[
  {"tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 56}, "save": {"grid": "id"}},
  {"note": "8 cells of (alpha, theta, rPlus, rMinus, phi0.x, phi0.y, phi0.z). theta = pi/8.",
   "tool": "write_buffer", "arguments": {"id": "$grid", "values": [
    0, 0.39269908, 0, 0, 1, 0, 0,
    0, 0.39269908, 0, 0, 1, 0, 0,
    1, 0.39269908, 0, 0, 1, 0, 0,
    1, 0.39269908, 0, 0, 1, 0, 0,
    0, 0.39269908, 0, 0, 1, 0, 0,
    0, 0.39269908, 0, 0, 1, 0, 0,
    0, 0.39269908, 0, 0, 1, 0, 0,
    0, 0.39269908, 0, 0, 1, 0, 0]}},

  {"note": "Two steps forward: xyz then zyx, written back into the same buffer.",
   "tool": "run_batch", "arguments": {"calls": [
    {"bundle": "vof3d", "kernel": "vof4_plic_xyz",
     "inputs": {"grid": "$grid", "dims": [8, [1, 1]],
                "cfg": [{"re": 0.5, "im": 0.78539816}, [{"re": 0, "im": 0}, {"re": 0, "im": 0}]]},
     "out": {"out": "$grid"}},
    {"bundle": "vof3d", "kernel": "vof4_plic_zyx",
     "inputs": {"grid": "$grid", "dims": [8, [1, 1]],
                "cfg": [{"re": 0.5, "im": 0.78539816}, [{"re": 0, "im": 0}, {"re": 0, "im": 0}]]},
     "out": {"out": "$grid"}}]},
   "expect": {"faultBits": 0}},
  {"note": "alpha is every 7th value. The slab has moved 0.65328 cells toward +x.",
   "tool": "read_buffer", "arguments": {"id": "$grid"},
   "expect": {"values.7": {"approx": 0.0, "abs": 1e-6},
              "values.14": {"approx": 0.34672, "abs": 1e-4},
              "values.21": {"approx": 1.0, "abs": 1e-6},
              "values.28": {"approx": 0.65328, "abs": 1e-4},
              "values.15": {"approx": 1.9634954, "rel": 1e-5}}},

  {"note": "Two more steps: the flow has reversed, so the slab returns to cells 2 and 3.",
   "tool": "run_batch", "arguments": {"calls": [
    {"bundle": "vof3d", "kernel": "vof4_plic_xyz",
     "inputs": {"grid": "$grid", "dims": [8, [1, 1]],
                "cfg": [{"re": 0.5, "im": 0.78539816}, [{"re": 0, "im": 0}, {"re": 0, "im": 0}]]},
     "out": {"out": "$grid"}},
    {"bundle": "vof3d", "kernel": "vof4_plic_zyx",
     "inputs": {"grid": "$grid", "dims": [8, [1, 1]],
                "cfg": [{"re": 0.5, "im": 0.78539816}, [{"re": 0, "im": 0}, {"re": 0, "im": 0}]]},
     "out": {"out": "$grid"}}]},
   "expect": {"faultBits": 0}},
  {"tool": "read_buffer", "arguments": {"id": "$grid"},
   "expect": {"values.7": {"approx": 0.0, "abs": 1e-5},
              "values.14": {"approx": 1.0, "abs": 1e-5},
              "values.21": {"approx": 1.0, "abs": 1e-5},
              "values.28": {"approx": 0.0, "abs": 1e-5}}},

  {"note": "Differentiable kernel. Cell centres (x, y, z) for 8 cells of side 0.1 m.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 24}, "save": {"pts": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pts", "values": [
    0.05, 0.05, 0.05,  0.15, 0.05, 0.05,  0.25, 0.05, 0.05,  0.35, 0.05, 0.05,
    0.45, 0.05, 0.05,  0.55, 0.05, 0.05,  0.65, 0.05, 0.05,  0.75, 0.05, 0.05]}},
  {"note": "New buffers are zero-filled: all cells fluid (tag 0), velocity zero.",
   "tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 8}, "save": {"tags": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 24}, "save": {"vel": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 8}, "save": {"alpha0": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$alpha0", "values": [1, 1, 1, 1, 1, 1, 1, 1]}},

  {"note": "Coarse-only brick for phi = x - 0.4: a 4x4x4 coefficient lattice, x positions -0.8, 0, 0.8, 1.6.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 64}, "save": {"coarse": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$coarse", "values": [
    -1.2, -1.2, -1.2, -1.2, -1.2, -1.2, -1.2, -1.2, -1.2, -1.2, -1.2, -1.2, -1.2, -1.2, -1.2, -1.2,
    -0.4, -0.4, -0.4, -0.4, -0.4, -0.4, -0.4, -0.4, -0.4, -0.4, -0.4, -0.4, -0.4, -0.4, -0.4, -0.4,
    0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4,
    1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 8}, "save": {"pool": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1}, "save": {"slots": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$slots", "values": [-1]}},

  {"note": "Water volume in open fluid: 4 open cells of 0.001 m^3.",
   "tool": "run_kernel",
   "arguments": {"bundle": "vof3d", "kernel": "vof3_evolve_two_level_f64", "inputs": {
     "pts": "$pts", "bcTag": "$tags", "alpha0": "$alpha0", "vel": "$vel",
     "dims": [8, [1, 1]], "dx": 0.1, "dt": 0.02, "diff": 0.0, "cAlphaSmooth": 0.0, "steps": 2,
     "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
     "brickDims": {"nx": 1, "ny": 1, "nz": 1, "blockSize": 0, "bdx": 1, "bdy": 1, "bdz": 1,
                   "cnx": 2, "cny": 2, "cnz": 2, "symAxis": -1},
     "brickGeom": {"fineOrigin": {"x": 0, "y": 0, "z": 0}, "fineSpacing": {"x": 1, "y": 1, "z": 1},
                   "coarseOrigin": {"x": 0, "y": 0, "z": 0},
                   "coarseSpacing": {"x": 0.8, "y": 1, "z": 1}, "symValue": 0},
     "pose": {"cg": {"x": 0, "y": 0, "z": 0}, "pivot": {"x": 0, "y": 0, "z": 0},
              "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}}, "demihullOffset": 0},
     "epsSdf": 0.05}},
   "expect": {"faultBits": 0, "outputs.out": {"approx": 0.004, "rel": 1e-9}}},

  {"note": "Gradient of that volume. Seed the output with 1.",
   "tool": "run_grad",
   "arguments": {"bundle": "vof3d", "kernel": "vof3_evolve_two_level_f64", "inputs": {
     "pts": "$pts", "bcTag": "$tags", "alpha0": "$alpha0", "vel": "$vel",
     "dims": [8, [1, 1]], "dx": 0.1, "dt": 0.02, "diff": 0.0, "cAlphaSmooth": 0.0, "steps": 2,
     "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
     "brickDims": {"nx": 1, "ny": 1, "nz": 1, "blockSize": 0, "bdx": 1, "bdy": 1, "bdz": 1,
                   "cnx": 2, "cny": 2, "cnz": 2, "symAxis": -1},
     "brickGeom": {"fineOrigin": {"x": 0, "y": 0, "z": 0}, "fineSpacing": {"x": 1, "y": 1, "z": 1},
                   "coarseOrigin": {"x": 0, "y": 0, "z": 0},
                   "coarseSpacing": {"x": 0.8, "y": 1, "z": 1}, "symValue": 0},
     "pose": {"cg": {"x": 0, "y": 0, "z": 0}, "pivot": {"x": 0, "y": 0, "z": 0},
              "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}}, "demihullOffset": 0},
     "epsSdf": 0.05},
     "cotangents": {"dOut": 1.0}},
   "save": {"dAlpha": "gradOutputs.out_alpha0"},
   "expect": {"gradOutputs.out_dx": {"approx": 0.12, "rel": 1e-6}}},
  {"note": "d(volume)/d(alpha0) per cell: 0 inside the body, dx^3 in open fluid.",
   "tool": "read_buffer", "arguments": {"id": "$dAlpha"},
   "expect": {"values.1": {"approx": 0.0, "abs": 1e-9},
              "values.6": {"approx": 0.001, "rel": 1e-6}}}
]
```

## Viewing results

- `open_view_field` shows a plain scalar buffer with one value per cell. The cell buffer has 7
  values per cell, so copy `alpha` out first: read the grid with `read_buffer`, keep every 7th
  value, and `write_buffer` them into a new `f32` buffer of length `N`. `read_buffer` returns at
  most 64 KB per call (about 2,300 cells here), so read larger grids in pieces with
  `element_offset` and `count`, or `save_buffer` the grid and slice the file.
- Then `open_view_field(buffer=<alpha>, dims=[nx, ny, nz], layout='xyz', colormap='ocean', min=0,
  max=1)`. `layout='xyz'` matches this bundle's cell order; the default `'zyx'` scrambles the picture.
- Volume conservation over time: sum `alpha` after each batch of steps and plot it with
  `open_view_plot`. For the PLIC pair the sum stays constant to about one part in 10^5.
- `alpha0` and the gradient `out_alpha0` of `vof3_evolve_two_level_f64` are already one `f64` per
  cell and can go straight to `open_view_field` with `layout='xyz'`.

## Pitfalls

- **Legacy kernels.** `vof1_mules_limiters` and `vof2_mules_advance` are kept for comparison with
  older results. On the 128^3 LeVeque benchmark the PLIC pair has 0.41 % shape error and
  second-order convergence; the best MULES setting has 4.3 %. Do not start new work on MULES.
- **Always alternate `xyz` and `zyx`.** Repeating one of them still runs, but loses the
  second-order accuracy of the pair.
- **Courant number above 1 is not reported.** The PLIC step moves water at most one cell, so too
  large a `dtDx` gives a slower, wrong motion with `faultBits` still 0. Check
  `dtDx * max|phi0|` yourself.
- **Divergent face velocities change the volume.** `phi0` must be a discretely divergence-free set
  of face fluxes. A uniform value in every cell is divergence-free; cell-centre samples of a
  swirling field are not. Build them from a stream function on cell edges, as the LeVeque
  benchmark script does.
- **`theta` is stored per cell.** Changing `cfg` does not reset it. To restart a time-reversing
  flow, rewrite `theta` in every cell.
- **Unreadable output buffer.** Without `out`, the result is a new struct buffer that
  `read_buffer` and `buffer_stats` refuse (`does not support inline unpacking for dtype 'Tuple2'`).
  It can still be passed as the `grid` input of the next call. To read values, send the result
  into an `f32` buffer of length `7*N` through `out`.
- **`vof3_evolve_two_level_f64` does not conserve volume near walls.** Its advection is written in
  non-conservative form. Away from boundaries a uniform velocity carries a slab with no change in
  volume, but a velocity that points into a wall or into the body removes water there. Give it a
  velocity field with no flow through walls.
- **`f64` brick buffers.** `pool` and `coarse` for `vof3_evolve_two_level_f64` must be `f64`. The
  `f32` buffers from `load_sdf_brick` fail the size check.
