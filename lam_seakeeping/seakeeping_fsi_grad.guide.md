---
title: Differentiable Two-Phase Hull Flow and 6-DOF Motion
category: Adjoint Optimization (@grad)
summary: Time-steps water and air around an SDF-brick hull and returns its drag or its 6-DOF motion, with reverse-mode gradients for hull shape, pose, foils, waves, fluid and rigid-body inputs.
---

# Differentiable Two-Phase Hull Flow and 6-DOF Motion (`seakeeping_fsi_grad`)

Steps water and air on a uniform grid around a hull given as a two-level SDF brick, with up to four
analytic foils, a wave maker, absorbing beaches and a uniform stream. The `sk_evolve_two_level_fsi`
kernels hold the hull fixed and return the x-force on it after `steps` time steps. The
`sk_evolve_two_level_6dof` kernels let the hull move as a rigid body and return where it ends up and
the mean loads on it. Each runs a whole simulation in one call and works with `run_grad`, which
returns the derivative of the result with respect to every input: brick values (hull shape), pose,
foils, wave, fluid and rigid-body parameters. The flow model is laminar with a constant viscosity;
the `seakeeping` bundle is the forward-only solver with turbulence models.

## Conventions

- **Units and axes.** SI. `x` is the stream direction, `z` is up, gravity acts toward `-z`. Forces
  (N) and moments (N m, about the body's `cg`) are the load of the fluid on the body in tank axes.
- **Precision.** `_f64` kernels take `f64` buffers and `_f32` kernels `f32` buffers for every
  floating-point input; `bcTag` and `slots` are `i32` in both. The JSON values are the same. Buffer
  element types are not checked: a buffer of the wrong type is read as garbage without an error.
- **Grid.** `N = nx * ny * nz` cubic cells of size `dx` (m). `dims` is `[nx, [ny, nz]]`. Cell
  `(ix, iy, iz)` is at index `(ix*ny + iy)*nz + iz` (`z` fastest) in every per-cell buffer. `pts`
  holds the cell centres, 3 numbers per cell (`alloc_buffer('f64', 3*N)`), `dx` apart along each
  index. Per-cell vectors (`pts`, `vel0`, the velocity state) are flat buffers of `3*N` numbers.
- **`bcTag`** (`i32` per cell) says what each cell is:

  | Tag | Cell |
  |---|---|
  | 0 | Fluid. |
  | 1 | Wall: solid, nothing passes its faces. |
  | 2 | Atmosphere: not simulated, holds zero pressure. The top layer above a free surface. |
  | 3 | Open outlet: a fluid cell whose pressure is held at 0. |
  | 4 | Inlet, only where `ix = 0`: holds the `alpha0` water fraction and velocity `(uInf, 0, 0)`. |

  The outer faces of the grid are closed: a grid with no tags is a sealed box.
- **`spongeW`** (per cell, -1 to 1) marks relaxation zones; 0 is none. Where it is positive the cell
  is blended every step toward the incident wave (water fraction, velocity and pressure), fully at
  1: a wave maker. Where it is negative the cell is blended toward still water at `zRef` moving at
  `(uInf, 0, 0)`: a beach. The blend weight is a smooth step of `|spongeW|`. A linear ramp from 1 at
  the end of the tank to 0 over 10 to 14 cells was used for the wave runs behind this guide.
- **Start state.** `alpha0` is the water fraction (1 water, 0 air) and is also what inlet cells
  hold. `vel0` is the velocity (m/s). `p0` is the pressure (Pa) with the still-water hydrostatic
  part removed; start from zeros.
- **`phys`.** `rhoWater`, `rhoAir` (kg/m^3); `nu` (m^2/s, viscosity of both fluids); `nuAlpha`
  (m^2/s, diffusion that keeps the interface smooth); `gammaBrink` (1/s, rate at which fluid inside
  the body is forced to the body velocity; 350 to 500 in the reference drivers); `uInf` (m/s, inlet
  and beach speed); `gravZ` (m/s^2, positive, acting toward `-z`; 0 for a single fluid without
  gravity); `zRef` (m, still-water level); `cAlphaSmooth` (interface sharpening, 0 for none; the
  reference drivers use 0 to 0.75); `pcgMaxIt` (iteration cap of the pressure solver, 120 to 140).
- **`wave`**, the regular wave made where `spongeW > 0`:
  `[[amp, {"re": kx, "im": ky}], [{"re": omega0, "im": omegaE}, {"re": phase0, "im": depth}]]`.
  The surface is `amp * cos(psi)` plus the second-order Stokes term, with
  `psi = kx*x + ky*y - (phase0 + omegaE*t)`. `amp` is in m, `kx`, `ky` in rad/m, `phase0` in rad,
  `depth` is the water depth (m). `omega0` (rad/s) is the wave frequency in still water and sets the
  orbital speeds; `omegaE` is the frequency seen in the tank, `omega0 + kx*uInf`. `t` starts at 0
  and advances inside the kernel. For no wave use `amp = 0` and any positive `depth`.
- **`seaComps`** adds `K` linear wave components when `seaEnable` is 1: a flat buffer of `6*K`
  numbers, `amp, kx, ky, omega0, omegaE, phase0` per component, same meaning as in `wave`. They use
  the `depth` of `wave`. With `seaEnable = 0` the buffer is ignored but must exist (6 zeros).
- **Body.** `pool`, `slots`, `coarse`, `brickDims`, `brickGeom` are a two-level SDF brick (negative
  inside); the `sdf_mesh_bake` guide gives the layout. `pool` and `coarse` must be in the kernel's
  precision; `sdf_mesh_bake`, `load_sdf_brick` and `provide_from_file` produce `f32`. A brick with
  every slot `-1` uses `coarse` alone and `pool` can be one unused number, as in the example.
  - `pose` (FSI kernels): `{"cg": {x, y, z}, "pivot": {x, y, z}, "quat": {"wx": {"re": w, "im": x},
    "yz": {"re": y, "im": z}}, "demihullOffset": d}`. The brick point `pivot` sits at tank point
    `cg`; the unit quaternion rotates brick axes into tank axes (right-handed).
  - The 6-DOF kernels take `pivot` and `demiOff` separately and the position and attitude from the
    rigid-body state.
  - `demihullOffset` / `demiOff` (m): with a half brick (`symAxis = 1`) a positive value gives two
    hulls centred on `y = +d` and `y = -d` in brick axes. 0 for a monohull.
  - `epsSdf` (m): half-width of the smoothed body surface. The body fraction `chi` goes from 1 at
    `phi <= -epsSdf` to 0 at `phi >= epsSdf`. Use about one cell (0.85 to 1.0 `dx`).
  - `foils`: exactly 4 foil records, the same record as in `sdf_raymarch`, whose guide explains the
    fields. An entry with `active: false` is ignored and may be all zeros, but every field must be
    present; the example shows one in full.
- **Rigid body** (6-DOF kernels). The state `rigid0` / `stRigid` is `{"cg", "quat", "vel", "omega",
  "accEff", "alphaBEff", "limitHits"}`: position of the centre of gravity (m), attitude (as
  `pose.quat`), velocity (m/s) and angular velocity (rad/s) in tank axes, the accelerations of the
  previous step (start with zeros) and a counter (start with 0). `rigidCfg` is:
  - `mass` (kg), `inertiaB` (kg m^2, principal moments about the brick axes), `gravity` (m/s^2,
    weight is `mass * gravity` toward `-z`; independent of `phys.gravZ`);
  - `dofMask`: sum of 1, 2, 4 for motion along tank `x`, `y`, `z` and 8, 16, 32 for roll, pitch, yaw
    about the body axes. 0 holds the body (its `vel` and `omega` are then ignored), 4 is heave only,
    28 heave, roll and pitch, 63 all six;
  - `gammaRelax`: 1 uses each step's acceleration as computed; below 1 it is blended with the
    previous one, which the source recommends only when the water moved by the body weighs as much
    as the body and the motion is otherwise unstable;
  - `fTare`, `mTare` (N, N m): subtracted from the fluid force and moment;
  - `omegaMoor` (rad/s): natural frequency of a soft spring and damper that hold `x`, `y` and yaw
    near `cgRef`; 0 for none;
  - `cgRef`, `posLim` (m): each free translation is kept within `cgRef +/- posLim`.
- **Results.**
  - FSI kernels: one number, `F_x` (N) at the last step, positive toward `+x`. `run_kernel` returns
    it as `outputs.out`, `run_grad` as `primalOutputs.out_0`.
  - `sk_evolve_two_level_6dof_*`: `{"cg", "rpy", "vel", "omega", "meanForce", "meanMoment",
    "meanMotSq", "limitHits", "wallHits"}`. `rpy` is roll, pitch, yaw (rad). `meanForce` and
    `meanMoment` (about `cg`) are averages over the steps. `meanMotSq` holds the averages of heave
    squared (`cg.z` minus its start value), roll squared and pitch squared. `limitHits` counts the
    steps a translation was stopped by `posLim`. `wallHits` counts the steps the hull covered a cell
    next to a wall.
  - `sk_step_two_level_6dof_f64`: the new fluid state in the buffers named in `out`, and
    `outputs.out_1 = {"_1": <rigid state>, "_2": {"_1": tNext, "_2": {"_1": F, "_2": {"_1": M,
    "_2": touch}}}}` with `touch = 1` when the hull covered a cell next to a wall.
- **Gradients.** `run_grad` returns `gradOutputs.out_<input>` for every input except the integer
  ones: a buffer id for a buffer input (same layout as the input) and JSON with the same field names
  for a value input. Each entry is the derivative of the result with respect to that input. Buffers
  that `run_grad` allocates for `pts`, `vel0` and `seaComps` have a struct element type that
  `read_buffer` rejects; pass your own flat buffer in `grad_out`, for example
  `{"out_coarse": id}`. The FSI kernels need no seed. The 6-DOF kernels return several numbers, so
  say which one to differentiate:
  `cotangents: {"dOut": {...}}` with all seven vector fields of the result present, 1 in the wanted
  component and 0 elsewhere (the gradient of a weighted sum if several are non-zero).

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `sk_evolve_two_level_fsi_f64` | `@grad` | Fixed hull at `pose`. Runs `steps` time steps from `alpha0`, `vel0`, `p0` and returns the x-force on the hull at the last step. The objective for shape, trim and foil optimization. |
| `sk_evolve_two_level_fsi_f32` | `@grad` | The same in `f32`, about twice as fast. In the example configuration the drag differs by 5e-7 and the shape gradient by 1e-4 of its largest value. |
| `sk_evolve_two_level_6dof_f64` | `@grad` | Hull moving as a rigid body from `rigid0` under fluid loads, weight, mooring and limits (`rigidCfg`). Returns the final position, attitude and velocities, the mean force and moment, and the mean squared heave, roll and pitch. With `dofMask = 0` the hull is held and the result is the mean load. |
| `sk_evolve_two_level_6dof_f32` | `@grad` | The same in `f32`. |
| `sk_step_two_level_6dof_f64` | forward | One time step of the same 6-DOF solver with the state passed in and out (`stFluid.alpha`, `stFluid.vel`, `stFluid.p`, `stRigid`, `tCur`). Use it to record time histories or look at the fields. Thirty calls reproduced a 30-step `sk_evolve_two_level_6dof_f64` run to 8 digits. No gradient. |

## Pipeline

1. **Build the tank.** Write `pts`, `bcTag`, `spongeW`, `alpha0`, `vel0`, `p0` and a `seaComps`
   buffer. Two layouts were run for this guide. A closed tank (walls or untagged sides, an
   atmosphere layer on top) keeps still water still to 1e-10 m/s and suits hydrostatics, decay tests
   and waves without a current: add a wave maker at one end and a beach at the other, and start
   from `alpha0 = 1 / (1 + exp(2*(z - zRef)/dx))` in fluid cells, the profile the sponges blend
   toward. A channel (inlet on `ix = 0`, outlet on the last layer) carries a stream `uInf`; start it
   from rest or from `(uInf, 0, 0)`.
2. **Give the body.** Brick buffers in the kernel's precision, `pose` or the rigid-body state,
   `epsSdf` and four foil records. Keep the hull at least `epsSdf` plus one cell from walls and
   the atmosphere layer, and five or more cells behind an inlet.
3. **Run forward once** with `run_kernel` and check `faultBits = 0` and that the number is
   plausible. The reference drivers use `uInf * dt / dx` of 0.1 to 0.25.
4. **Differentiate.** `run_grad` with the same inputs returns the result and all gradients. It took
   about 4 times as long as the forward run (27,648 cells, 40 steps, `f64`: 1.4 s and 5.7 s).
5. **Update the design.** For a buffer input (`coarse`, `pool`: the hull shape) call
   `step_optimizer(param_buffer, grad_buffer, lr, ...)`, which changes the buffer in place, then go
   back to step 4. For a value input (`pose`, a foil, `rigidCfg`) read the gradient from
   `gradOutputs`, change the value yourself and pass it in the next call.
6. **Motion.** For the response of a free body use `sk_evolve_two_level_6dof_*`. Start with
   `dofMask = 0` and read `meanForce.z`: it must balance the weight, so set `mass` to
   `meanForce.z / gravity`, or keep the mass and put the difference in `fTare.z`. Then free the
   wanted axes, with `cgRef` at the start position and `posLim` positive. To seed several results
   from one simulation, call `run_grad` with `mode: 'fwd'`, which returns `outputs.out_0` and a
   `tapeId`, then `mode: 'bwd'` with `tape_id` and `cotangents` once per result, then
   `destroy_tape`.

## Worked example

A grid of 16 x 10 x 10 cells with `dx = 0.1` m and a cube of side `a = 0.4` m, stored as a
coarse-only brick. The `@data:` arrays live in `seakeeping_fsi_grad.guide.data.json` beside this
guide in laminate-physics and are not shipped with the plugin; each step's note says how to build
the array.

First the cube is held half immersed in a closed tank of still water (`dofMask = 0`). The fluid
force must be the buoyancy `rho g a^2 T = 1000 * 9.81 * 0.4^2 * 0.2 = 313.92` N, straight up and
with no moment. The solver returns 326.86 N, 4% more: the hull surface is smeared over one cell
either side (`epsSdf`). The horizontal force and the moment are zero to 1e-10.

Then the same cube sits fully immersed in a channel of water without gravity, with a 1 m/s stream.
After 20 steps the drag `F_x` is 187.71 N, which is 2.3 times `0.5 rho U^2 a^2 = 80` N: the cube
blocks 16% of the channel, sits only 3 cells behind the inlet, and the grid is coarse (the same
case gave 117 N at half the cell size and 108 N at a third of it). `run_grad` returns the
gradients, and three of them can be checked without another run. With one fluid and no gravity
every force term is proportional to density, so `d(F_x)/d(rhoWater)` is
`F_x / rhoWater = 0.18771`. Moving `cg` by a distance moves the body exactly as moving `pivot` by
the opposite distance, so the two `x` gradients are equal and opposite (-164.54 and +164.54 N/m,
negative because the drag falls as the cube moves away from the inlet). The setup is symmetric in
`y`, so `d(F_x)/d(cg.y)` is zero.

The design variable is `coarse`, the 729 signed-distance values that define the shape, and the
objective is `F_x`. One plain gradient-descent step, `coarse <- coarse - lr * g` with `lr = 1e-5`,
gives a full check of `g`: to first order the drag must change by `-lr * |g|^2`, and
`step_optimizer` reports `|g| = 145.22` as `gradNorm`, so the prediction is
`187.7103 - 1e-5 * 145.22^2 = 187.4994` N. The second `run_grad` returns 187.4956 N: a change of
-0.2147 N against the predicted -0.2109 N, within 2%, the rest being curvature. The last step is
an Adam update with `lr = 0.002`, which moves each coefficient that has a gradient by about 2 mm.
Repeating `run_grad` and that `step_optimizer` call gave 184.07, 179.63, 174.01 and 168.37 N.

```json lamp-example
[
  {"note": "Cell centres, 3 per cell: x = 0.05 + 0.1*ix, y = -0.45 + 0.1*iy, z = -0.45 + 0.1*iz at index (ix*10 + iy)*10 + iz.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 4800}, "save": {"pts": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pts", "values": "@data:pts"}},
  {"note": "Closed tank: 2 (atmosphere) where iz = 9; else 1 (wall) where ix = 0, ix = 15, iy = 0, iy = 9 or iz = 0; else 0.",
   "tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1600}, "save": {"tagTank": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$tagTank", "values": "@data:tagTank"}},
  {"note": "Still water up to z = 0: 1 in fluid cells (tag 0) with iz <= 4, else 0.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 1600}, "save": {"alphaTank":
    "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$alphaTank", "values": "@data:alphaTank"}},
  {"note": "Channel: 4 (inlet) where ix = 0, 3 (outlet) where ix = 15, else 0.",
   "tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1600}, "save": {"tagStream":
    "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$tagStream", "values": "@data:tagStream"}},
  {"note": "All water: 1 in every cell.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 1600}, "save": {"alphaStream":
    "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$alphaStream", "values": "@data:alphaStream"}},
  {"note": "A zero buffer that serves as spongeW (no sponge) and as p0.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 1600}, "save": {"zeros": "id"}},
  {"note": "Fluid at rest: 3 zeros per cell.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 4800}, "save": {"vel0": "id"}},
  {"note": "One unused sea component.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 6}, "save": {"sea": "id"}},
  {"note": "Coarse-only brick: no fine block is stored, so pool is a placeholder and the one slot is -1.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 1}, "save": {"pool": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1}, "save": {"slots": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$slots", "values": [-1]}},
  {"note": "Cube of side 0.4 m: max(|x|, |y|, |z|) - 0.2 on the padded 9 x 9 x 9 lattice x, y, z = -0.4, -0.3, ..., 0.4, index (px*9 + py)*9 + pz.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 729}, "save": {"coarse": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$coarse", "values": "@data:coarse"}},
  {"note": "Receives d(F_x)/d(coarse), same layout as coarse.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 729}, "save": {"gCoarse": "id"}},
  {"note": "Held cube floating at half depth in the closed tank, 2 steps. Buoyancy is rho g a^2 T = 313.92 N.",
   "tool": "run_kernel", "arguments": {"bundle": "seakeeping_fsi_grad", "kernel":
    "sk_evolve_two_level_6dof_f64", "inputs": {"pts": "$pts", "bcTag": "$tagTank", "spongeW":
    "$zeros", "alpha0": "$alphaTank", "vel0": "$vel0", "p0": "$zeros", "rigid0": {"cg": {"x": 0.8,
    "y": 0, "z": 0}, "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}}, "vel": {"x": 0,
    "y": 0, "z": 0}, "omega": {"x": 0, "y": 0, "z": 0}, "accEff": {"x": 0, "y": 0, "z": 0},
    "alphaBEff": {"x": 0, "y": 0, "z": 0}, "limitHits": 0}, "dims": [16, [10, 10]], "dx": 0.1, "dt":
    0.01, "steps": 2, "phys": {"rhoWater": 1000, "rhoAir": 1.2, "nu": 0.001, "nuAlpha": 0.001,
    "gammaBrink": 400, "uInf": 0, "gravZ": 9.81, "zRef": 0, "cAlphaSmooth": 0, "pcgMaxIt": 140},
    "wave": [[0, {"re": 0, "im": 0}], [{"re": 0, "im": 0}, {"re": 0, "im": 1}]], "seaComps": "$sea",
    "seaEnable": 0, "rigidCfg": {"mass": 32, "inertiaB": {"x": 0.85, "y": 0.85, "z": 0.85},
    "gravity": 9.81, "gammaRelax": 1, "omegaMoor": 0, "fTare": {"x": 0, "y": 0, "z": 0}, "mTare":
    {"x": 0, "y": 0, "z": 0}, "posLim": {"x": 0.2, "y": 0.2, "z": 0.2}, "cgRef": {"x": 0.8, "y": 0,
    "z": 0}, "dofMask": 0}, "pool": "$pool", "slots": "$slots", "coarse": "$coarse", "brickDims":
    {"nx": 7, "ny": 7, "nz": 7, "blockSize": 8, "bdx": 1, "bdy": 1, "bdz": 1, "cnx": 7, "cny": 7,
    "cnz": 7, "symAxis": -1}, "brickGeom": {"fineOrigin": {"x": -0.3, "y": -0.3, "z": -0.3},
    "fineSpacing": {"x": 0.1, "y": 0.1, "z": 0.1}, "coarseOrigin": {"x": -0.3, "y": -0.3, "z":
    -0.3}, "coarseSpacing": {"x": 0.1, "y": 0.1, "z": 0.1}, "symValue": 0}, "pivot": {"x": 0, "y":
    0, "z": 0}, "demiOff": 0, "foils": [{"section":{"thickness":0, "xThickness":0, "camber":0,
    "xCamber":0, "leRadius":0, "teWedge":0, "leCamberAngle":0, "teCamberAngle":0, "teThickness":0,
    "hasLeRadius":false, "hasTeWedge":false, "hasLeCamberAngle":false, "hasTeCamberAngle":false},
    "planform":{"spanMin":0, "spanMax":0, "chordRoot":0, "chordTip":0, "sweepTip":0,
    "dihedralTip":0, "twistRoot":0, "twistTip":0, "dThicknessTip":0, "dCamberTip":0, "tipRadius":0,
    "capMin":false}, "mountOrigin":{"x":0, "y":0, "z":0}, "mountQuat":{"wx":{"re":0, "im":0},
    "yz":{"re":0, "im":0}}, "symAxis":0, "symValue":0, "demiOff":0, "csgOp":0, "smoothK":0,
    "active":false}, {"section":{"thickness":0, "xThickness":0, "camber":0, "xCamber":0,
    "leRadius":0, "teWedge":0, "leCamberAngle":0, "teCamberAngle":0, "teThickness":0,
    "hasLeRadius":false, "hasTeWedge":false, "hasLeCamberAngle":false, "hasTeCamberAngle":false},
    "planform":{"spanMin":0, "spanMax":0, "chordRoot":0, "chordTip":0, "sweepTip":0,
    "dihedralTip":0, "twistRoot":0, "twistTip":0, "dThicknessTip":0, "dCamberTip":0, "tipRadius":0,
    "capMin":false}, "mountOrigin":{"x":0, "y":0, "z":0}, "mountQuat":{"wx":{"re":0, "im":0},
    "yz":{"re":0, "im":0}}, "symAxis":0, "symValue":0, "demiOff":0, "csgOp":0, "smoothK":0,
    "active":false}, {"section":{"thickness":0, "xThickness":0, "camber":0, "xCamber":0,
    "leRadius":0, "teWedge":0, "leCamberAngle":0, "teCamberAngle":0, "teThickness":0,
    "hasLeRadius":false, "hasTeWedge":false, "hasLeCamberAngle":false, "hasTeCamberAngle":false},
    "planform":{"spanMin":0, "spanMax":0, "chordRoot":0, "chordTip":0, "sweepTip":0,
    "dihedralTip":0, "twistRoot":0, "twistTip":0, "dThicknessTip":0, "dCamberTip":0, "tipRadius":0,
    "capMin":false}, "mountOrigin":{"x":0, "y":0, "z":0}, "mountQuat":{"wx":{"re":0, "im":0},
    "yz":{"re":0, "im":0}}, "symAxis":0, "symValue":0, "demiOff":0, "csgOp":0, "smoothK":0,
    "active":false}, {"section":{"thickness":0, "xThickness":0, "camber":0, "xCamber":0,
    "leRadius":0, "teWedge":0, "leCamberAngle":0, "teCamberAngle":0, "teThickness":0,
    "hasLeRadius":false, "hasTeWedge":false, "hasLeCamberAngle":false, "hasTeCamberAngle":false},
    "planform":{"spanMin":0, "spanMax":0, "chordRoot":0, "chordTip":0, "sweepTip":0,
    "dihedralTip":0, "twistRoot":0, "twistTip":0, "dThicknessTip":0, "dCamberTip":0, "tipRadius":0,
    "capMin":false}, "mountOrigin":{"x":0, "y":0, "z":0}, "mountQuat":{"wx":{"re":0, "im":0},
    "yz":{"re":0, "im":0}}, "symAxis":0, "symValue":0, "demiOff":0, "csgOp":0, "smoothK":0,
    "active":false}], "epsSdf": 0.1}}, "expect": {"outputs.out.meanForce.z": {"approx": 313.92,
    "rel": 0.06}, "outputs.out.meanForce.x": {"approx": 0, "abs": 0.001},
    "outputs.out.meanMoment.y": {"approx": 0, "abs": 0.001}, "outputs.out.cg.z": 0,
    "outputs.out.limitHits": 0, "outputs.out.wallHits": 0, "faultBits": 0}},
  {"note": "Drag after 20 steps in a 1 m/s stream, and its gradient with respect to every input.",
   "tool": "run_grad", "arguments": {"bundle": "seakeeping_fsi_grad", "kernel":
    "sk_evolve_two_level_fsi_f64", "inputs": {"pts": "$pts", "bcTag": "$tagStream", "spongeW":
    "$zeros", "alpha0": "$alphaStream", "vel0": "$vel0", "p0": "$zeros", "dims": [16, [10, 10]],
    "dx": 0.1, "dt": 0.02, "steps": 20, "phys": {"rhoWater": 1000, "rhoAir": 1.2, "nu": 0.0005,
    "nuAlpha": 0.0001, "gammaBrink": 500, "uInf": 1, "gravZ": 0, "zRef": 0, "cAlphaSmooth": 0,
    "pcgMaxIt": 140}, "wave": [[0, {"re": 0, "im": 0}], [{"re": 0, "im": 0}, {"re": 0, "im": 1}]],
    "seaComps": "$sea", "seaEnable": 0, "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
    "brickDims": {"nx": 7, "ny": 7, "nz": 7, "blockSize": 8, "bdx": 1, "bdy": 1, "bdz": 1, "cnx": 7,
    "cny": 7, "cnz": 7, "symAxis": -1}, "brickGeom": {"fineOrigin": {"x": -0.3, "y": -0.3, "z":
    -0.3}, "fineSpacing": {"x": 0.1, "y": 0.1, "z": 0.1}, "coarseOrigin": {"x": -0.3, "y": -0.3,
    "z": -0.3}, "coarseSpacing": {"x": 0.1, "y": 0.1, "z": 0.1}, "symValue": 0}, "pose": {"cg":
    {"x": 0.6, "y": 0, "z": 0}, "pivot": {"x": 0, "y": 0, "z": 0}, "quat": {"wx": {"re": 1, "im":
    0}, "yz": {"re": 0, "im": 0}}, "demihullOffset": 0}, "foils": [{"section":{"thickness":0,
    "xThickness":0, "camber":0, "xCamber":0, "leRadius":0, "teWedge":0, "leCamberAngle":0,
    "teCamberAngle":0, "teThickness":0, "hasLeRadius":false, "hasTeWedge":false,
    "hasLeCamberAngle":false, "hasTeCamberAngle":false}, "planform":{"spanMin":0, "spanMax":0,
    "chordRoot":0, "chordTip":0, "sweepTip":0, "dihedralTip":0, "twistRoot":0, "twistTip":0,
    "dThicknessTip":0, "dCamberTip":0, "tipRadius":0, "capMin":false}, "mountOrigin":{"x":0, "y":0,
    "z":0}, "mountQuat":{"wx":{"re":0, "im":0}, "yz":{"re":0, "im":0}}, "symAxis":0, "symValue":0,
    "demiOff":0, "csgOp":0, "smoothK":0, "active":false}, {"section":{"thickness":0, "xThickness":0,
    "camber":0, "xCamber":0, "leRadius":0, "teWedge":0, "leCamberAngle":0, "teCamberAngle":0,
    "teThickness":0, "hasLeRadius":false, "hasTeWedge":false, "hasLeCamberAngle":false,
    "hasTeCamberAngle":false}, "planform":{"spanMin":0, "spanMax":0, "chordRoot":0, "chordTip":0,
    "sweepTip":0, "dihedralTip":0, "twistRoot":0, "twistTip":0, "dThicknessTip":0, "dCamberTip":0,
    "tipRadius":0, "capMin":false}, "mountOrigin":{"x":0, "y":0, "z":0}, "mountQuat":{"wx":{"re":0,
    "im":0}, "yz":{"re":0, "im":0}}, "symAxis":0, "symValue":0, "demiOff":0, "csgOp":0, "smoothK":0,
    "active":false}, {"section":{"thickness":0, "xThickness":0, "camber":0, "xCamber":0,
    "leRadius":0, "teWedge":0, "leCamberAngle":0, "teCamberAngle":0, "teThickness":0,
    "hasLeRadius":false, "hasTeWedge":false, "hasLeCamberAngle":false, "hasTeCamberAngle":false},
    "planform":{"spanMin":0, "spanMax":0, "chordRoot":0, "chordTip":0, "sweepTip":0,
    "dihedralTip":0, "twistRoot":0, "twistTip":0, "dThicknessTip":0, "dCamberTip":0, "tipRadius":0,
    "capMin":false}, "mountOrigin":{"x":0, "y":0, "z":0}, "mountQuat":{"wx":{"re":0, "im":0},
    "yz":{"re":0, "im":0}}, "symAxis":0, "symValue":0, "demiOff":0, "csgOp":0, "smoothK":0,
    "active":false}, {"section":{"thickness":0, "xThickness":0, "camber":0, "xCamber":0,
    "leRadius":0, "teWedge":0, "leCamberAngle":0, "teCamberAngle":0, "teThickness":0,
    "hasLeRadius":false, "hasTeWedge":false, "hasLeCamberAngle":false, "hasTeCamberAngle":false},
    "planform":{"spanMin":0, "spanMax":0, "chordRoot":0, "chordTip":0, "sweepTip":0,
    "dihedralTip":0, "twistRoot":0, "twistTip":0, "dThicknessTip":0, "dCamberTip":0, "tipRadius":0,
    "capMin":false}, "mountOrigin":{"x":0, "y":0, "z":0}, "mountQuat":{"wx":{"re":0, "im":0},
    "yz":{"re":0, "im":0}}, "symAxis":0, "symValue":0, "demiOff":0, "csgOp":0, "smoothK":0,
    "active":false}], "epsSdf": 0.1}, "grad_out": {"out_coarse": "$gCoarse"}}, "expect":
    {"primalOutputs.out_0": {"approx": 187.71, "rel": 0.0002}, "gradOutputs.out_phys.rhoWater":
    {"approx": 0.18771, "rel": 0.0002}, "gradOutputs.out_pose.cg.x": {"approx": -164.54, "rel":
    0.001}, "gradOutputs.out_pose.pivot.x": {"approx": 164.54, "rel": 0.001},
    "gradOutputs.out_pose.cg.y": {"approx": 0, "abs": 0.001}, "faultBits": 0}},
  {"note": "Design update: coarse <- coarse - lr * gradient. gradNorm is the length of the gradient vector.",
   "tool": "step_optimizer", "arguments": {"param_buffer": "$coarse", "grad_buffer": "$gCoarse",
    "lr": 1e-05, "method": "sgd", "id": "check"}, "expect": {"gradNorm": {"approx": 145.22, "rel":
    0.001}, "step": 1}},
  {"note": "Gradient check: the drag must fall by lr * gradNorm^2 = 0.2109 N, to 187.4994 N.",
   "tool": "run_grad", "arguments": {"bundle": "seakeeping_fsi_grad", "kernel":
    "sk_evolve_two_level_fsi_f64", "inputs": {"pts": "$pts", "bcTag": "$tagStream", "spongeW":
    "$zeros", "alpha0": "$alphaStream", "vel0": "$vel0", "p0": "$zeros", "dims": [16, [10, 10]],
    "dx": 0.1, "dt": 0.02, "steps": 20, "phys": {"rhoWater": 1000, "rhoAir": 1.2, "nu": 0.0005,
    "nuAlpha": 0.0001, "gammaBrink": 500, "uInf": 1, "gravZ": 0, "zRef": 0, "cAlphaSmooth": 0,
    "pcgMaxIt": 140}, "wave": [[0, {"re": 0, "im": 0}], [{"re": 0, "im": 0}, {"re": 0, "im": 1}]],
    "seaComps": "$sea", "seaEnable": 0, "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
    "brickDims": {"nx": 7, "ny": 7, "nz": 7, "blockSize": 8, "bdx": 1, "bdy": 1, "bdz": 1, "cnx": 7,
    "cny": 7, "cnz": 7, "symAxis": -1}, "brickGeom": {"fineOrigin": {"x": -0.3, "y": -0.3, "z":
    -0.3}, "fineSpacing": {"x": 0.1, "y": 0.1, "z": 0.1}, "coarseOrigin": {"x": -0.3, "y": -0.3,
    "z": -0.3}, "coarseSpacing": {"x": 0.1, "y": 0.1, "z": 0.1}, "symValue": 0}, "pose": {"cg":
    {"x": 0.6, "y": 0, "z": 0}, "pivot": {"x": 0, "y": 0, "z": 0}, "quat": {"wx": {"re": 1, "im":
    0}, "yz": {"re": 0, "im": 0}}, "demihullOffset": 0}, "foils": [{"section":{"thickness":0,
    "xThickness":0, "camber":0, "xCamber":0, "leRadius":0, "teWedge":0, "leCamberAngle":0,
    "teCamberAngle":0, "teThickness":0, "hasLeRadius":false, "hasTeWedge":false,
    "hasLeCamberAngle":false, "hasTeCamberAngle":false}, "planform":{"spanMin":0, "spanMax":0,
    "chordRoot":0, "chordTip":0, "sweepTip":0, "dihedralTip":0, "twistRoot":0, "twistTip":0,
    "dThicknessTip":0, "dCamberTip":0, "tipRadius":0, "capMin":false}, "mountOrigin":{"x":0, "y":0,
    "z":0}, "mountQuat":{"wx":{"re":0, "im":0}, "yz":{"re":0, "im":0}}, "symAxis":0, "symValue":0,
    "demiOff":0, "csgOp":0, "smoothK":0, "active":false}, {"section":{"thickness":0, "xThickness":0,
    "camber":0, "xCamber":0, "leRadius":0, "teWedge":0, "leCamberAngle":0, "teCamberAngle":0,
    "teThickness":0, "hasLeRadius":false, "hasTeWedge":false, "hasLeCamberAngle":false,
    "hasTeCamberAngle":false}, "planform":{"spanMin":0, "spanMax":0, "chordRoot":0, "chordTip":0,
    "sweepTip":0, "dihedralTip":0, "twistRoot":0, "twistTip":0, "dThicknessTip":0, "dCamberTip":0,
    "tipRadius":0, "capMin":false}, "mountOrigin":{"x":0, "y":0, "z":0}, "mountQuat":{"wx":{"re":0,
    "im":0}, "yz":{"re":0, "im":0}}, "symAxis":0, "symValue":0, "demiOff":0, "csgOp":0, "smoothK":0,
    "active":false}, {"section":{"thickness":0, "xThickness":0, "camber":0, "xCamber":0,
    "leRadius":0, "teWedge":0, "leCamberAngle":0, "teCamberAngle":0, "teThickness":0,
    "hasLeRadius":false, "hasTeWedge":false, "hasLeCamberAngle":false, "hasTeCamberAngle":false},
    "planform":{"spanMin":0, "spanMax":0, "chordRoot":0, "chordTip":0, "sweepTip":0,
    "dihedralTip":0, "twistRoot":0, "twistTip":0, "dThicknessTip":0, "dCamberTip":0, "tipRadius":0,
    "capMin":false}, "mountOrigin":{"x":0, "y":0, "z":0}, "mountQuat":{"wx":{"re":0, "im":0},
    "yz":{"re":0, "im":0}}, "symAxis":0, "symValue":0, "demiOff":0, "csgOp":0, "smoothK":0,
    "active":false}, {"section":{"thickness":0, "xThickness":0, "camber":0, "xCamber":0,
    "leRadius":0, "teWedge":0, "leCamberAngle":0, "teCamberAngle":0, "teThickness":0,
    "hasLeRadius":false, "hasTeWedge":false, "hasLeCamberAngle":false, "hasTeCamberAngle":false},
    "planform":{"spanMin":0, "spanMax":0, "chordRoot":0, "chordTip":0, "sweepTip":0,
    "dihedralTip":0, "twistRoot":0, "twistTip":0, "dThicknessTip":0, "dCamberTip":0, "tipRadius":0,
    "capMin":false}, "mountOrigin":{"x":0, "y":0, "z":0}, "mountQuat":{"wx":{"re":0, "im":0},
    "yz":{"re":0, "im":0}}, "symAxis":0, "symValue":0, "demiOff":0, "csgOp":0, "smoothK":0,
    "active":false}], "epsSdf": 0.1}, "grad_out": {"out_coarse": "$gCoarse"}}, "expect":
    {"primalOutputs.out_0": {"approx": 187.4994, "abs": 0.011}, "faultBits": 0}},
  {"note": "Next iteration with Adam (the default method): each coefficient with a non-zero gradient moves by about lr.",
   "tool": "step_optimizer", "arguments": {"param_buffer": "$coarse", "grad_buffer": "$gCoarse",
    "lr": 0.002, "id": "shape"}, "expect": {"method": "adam", "step": 1, "updateNorm": {"min": 0.01,
    "max": 0.054}}}
]
```

## Viewing results

- **Fields.** Only `sk_step_two_level_6dof_f64` returns the flow. Pass flat buffers in `out`
  (`out_0_alpha` and `out_0_p` of `N`, `out_0_vel` of `3*N`); the same buffers can be the inputs of
  the next step. `open_view_field(buffer=<alpha>, dims=[nx, ny, nz], layout='xyz', mode='slice2d',
  axis='y', colormap='ocean', min=0, max=1)` shows the water in a vertical cut with `x` across and
  `z` up; `slice` is a fraction from 0 to 1 and defaults to the middle. The pressure buffer works
  the same way with `colormap='coolwarm'`. The velocity buffer has three numbers per cell: add
  `components=3` and `component='magnitude'`, `'x'`, `'y'` or `'z'` to show the speed or one
  component.
- **Shape gradient.** `open_view_field(buffer=<gCoarse>, dims=[cnx+2, cny+2, cnz+2], layout='xyz',
  mode='slice2d', axis='z', colormap='coolwarm', min=-m, max=m)`. Descent removes material where
  the value is negative and adds it where it is positive. `buffer_stats` gives its range.
- **Histories.** Collect `F_x` per iteration, or `cg`, `F` and `M` per step from
  `sk_step_two_level_6dof_f64`, and plot them with `open_view_plot` or `append_plot_points`.
- **The hull.** `sdf_raymarch` renders `f32` bricks. Keep an `f32` copy of `pool` and `coarse` to
  look at the shape; `pose` has the same layout there.

## Pitfalls

- **Check `faultBits`.** With `pcgMaxIt = 10` the example's pressure solve did not converge and the
  kernel returned `F_x = 0` with `faultBits = 16`; 40 and 140 gave the same converged result.
- **Every field of every value input is required**, including all fields of inactive foils. A
  missing one fails with "Expected numeric value, got nil" or "Expected boolean value, got nil".
  The foil gradient in `gradOutputs.out_foils` leaves out the integer and boolean fields, so it
  cannot be passed back as `foils`.
- **`f64` kernels need `f64` brick buffers.** `sdf_mesh_bake`, `load_sdf_brick` and
  `provide_from_file` give `f32`. Read the values and write them to `f64` buffers, or use the
  `_f32` kernels.
- **The 6-DOF gradient needs a seed.** Without `cotangents` `run_grad` fails with "Expected object
  for 'SkCut6DofOut__Cot'", and a seed that leaves out a vector field is rejected.
- **The FSI result is the force of the last step only.** Run enough steps for the start-up to pass:
  from rest the example returned 6314 N after 1 step, 775 N after 2, 204 N after 5 and 188 N after
  20.
- **Coarse grids overstate drag** (188 N, 117 N and 108 N at `dx` = 0.1, 0.05 and 0.033 m in the
  example), and the time step matters: `uInf * dt / dx` from 0.1 to 1.0 ran without faults but
  moved the drag from 191 N to 167 N.
- **The body must be several cells thick.** It is solid only where `chi > 0.5` at cell centres. A
  sphere of radius 0.3 m from a 0.4 m brick lattice on `dx = 0.25` m never got there and
  `d(F_x)/d(gammaBrink)` was exactly 0. A coarse brick also rounds shapes inward: a half-immersed
  sphere of radius 0.45 m on a 0.3 m lattice had 28% less buoyancy than `rho g V`.
- **Keep the hull clear of walls and the atmosphere layer.** Forces are summed over fluid cells
  only. Lowering the example cube toward the bed, its buoyancy was right with 1.5 cells of water
  under it, 25% low with 1 cell and 68% low with half a cell, and a cube half a cell from a side
  wall was pushed sideways with 54 N. `wallHits` and `touch` stayed 0 in all of these; they report
  only a hull that reaches the wall itself.
- **Keep the hull away from the inlet,** where the velocity is forced. With 1, 2, 3, 5 and 7 cells
  between the inlet layer and the example cube the drag was 360, 228, 188, 163 and 160 N.
- **An open outlet disturbs a free surface under gravity.** The outlet holds zero pressure at all
  heights, which is only right where the interface is sharp. In a still tank with an inlet and an
  outlet and `nuAlpha = 1e-3`, water near the outlet reached 0.9 m/s in 50 steps; with
  `nuAlpha = 0` and a sharp `alpha0` it stayed below 2e-4 m/s. Put a beach in front of the outlet
  or close the tank.
- **Match `alpha0` to the sponges.** A sharp step in `alpha0` next to a sponge zone raised
  disturbances of 8 to 10 mm in mid-tank with no wave at all; the smooth profile of Pipeline
  step 1 left under 1 mm.
- **Waves lose height on the way.** At 16 cells per wavelength and 0.02 m amplitude the wave was
  30% lower one to two wavelengths from the maker.
- **Set `cgRef` and `posLim`.** A free translation is clamped to `cgRef +/- posLim` at once: a body
  starting at `x = 0.8` with `cgRef = (0, 0, 0)` and `posLim = 0.3` was moved to `x = 0.3` in one
  step and `limitHits` became 1.
- **`dofMask = 0` ignores the body's velocity.** A held body does not push the fluid even if
  `rigid0.vel` is set.
- **Descent on the shape alone shrinks the body.** Less body is less drag: after the example's two
  updates the mean of `coarse` had risen by 0.2 mm. Bound the change with `min_buffer` and
  `max_buffer` of `step_optimizer`, or remove the volume-changing part of the gradient before the
  step.
- **Finite-difference checks need small steps and `f64`.** For `cg.x` in the example the central
  difference was 1% off with a 1e-3 m step and agreed with `run_grad` to 1e-5 with 1e-6 m.
