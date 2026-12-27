---
title: Single-Phase Lattice-Boltzmann LES
category: 2-Phase & Viscous CFD
summary: Single-phase 3D lattice-Boltzmann large-eddy simulation (D3Q19) for wakes and eddy decay, with block or SDF-brick bodies, sponge zones, and mass, energy, momentum and body-force diagnostics.
---

# Single-Phase Lattice-Boltzmann LES (`les`)

Simulates one incompressible fluid (no free surface) on a uniform 3D grid with a D3Q19
lattice-Boltzmann method, a regularized collision and an optional Vreman or WALE subgrid model. Use
it for wakes behind foils and bodies, vortex decay and other fully submerged flows. Bodies are
either whole solid cells (`les4_d3q19_les_step`) or a smooth surface sampled from an SDF brick
(`les0_sdf_*` then `les4_sdf_d3q19_les_step`); prefer the SDF path for anything curved.

For flows with a water surface use `interfoam`. All quantities here are in lattice units, not SI.

## Conventions

- **Lattice units.** The cell size is 1, the time step is 1 and the density is close to 1.
  Velocities are in cells per step, viscosity `nu0` in cells^2 per step, forces in momentum per
  step. Choose a lattice speed `U` first, then `nu0 = U * L / Re` with the reference length `L` in
  cells. The collision rate is `omega = 1 / (3*nu0 + 0.5)`.
- **Speed limit.** The method is only valid at low Mach number, `Ma = U * sqrt(3)`. The validation
  runs use `U = 0.08` to `0.085` (`Ma` about 0.14). Keep every velocity in the flow below about 0.1.
- **Grid and cell order.** `dims` is `[nx, [ny, nz]]`. Cell `(ix, iy, iz)` is at flat index
  `(ix*ny + iy)*nz + iz`: `z` varies fastest. `N = nx*ny*nz` comes from the buffer length. The grid
  wraps around (periodic) in all three directions.
- **State buffer (`stateGrid`).** 23 `f32` per cell; allocate `alloc_buffer(dtype='f32',
  length=23*N)`. Values 0 to 18 are the populations, in this order of lattice direction:
  rest; `+x`, `-x`; `+y`, `-y`; `+z`, `-z`; `(+x+y)`, `(-x-y)`; `(+x-y)`, `(-x+y)`; `(+x+z)`,
  `(-x-z)`; `(+x-z)`, `(-x+z)`; `(+y+z)`, `(-y-z)`; `(+y-z)`, `(-y+z)`. Values 19 to 21 are the
  velocity `u.x, u.y, u.z` and value 22 is the subgrid viscosity `nuSgs`. The velocity slots are an
  input as well as an output: the next step takes its velocity gradients from them.
- **Equilibrium.** A fluid at density `rho` and velocity `u` has populations
  `w * rho * (1 - 1.5*|u|^2 + 3*(c.u) + 4.5*(c.u)^2)`, with `c` the lattice direction and `w` =
  1/3 (rest), 1/18 (axis directions), 1/36 (diagonals).
- **Starting a flow without writing populations.** A new buffer is all zeros, which is not a valid
  state. Run one step with every cell marked as sponge and `spongeRate = 1`: each cell is then set
  exactly to equilibrium at density 1 and velocity `uInf`. Then switch to the real cell flags.
- **Cell flags, block bodies (`bcGrid`).** One `i32` per cell: `0` fluid, `1` solid (no-slip, by
  bounce-back), `2` sponge. A sponge cell is pulled toward equilibrium at `uInf` by the fraction
  `spongeRate` each step; use it for inflow and outflow zones.
- **Cell geometry, SDF bodies.** `les0_sdf_two_level_geom` returns a buffer of 8 bytes per cell:
  an `i32` flag and an `f32` distance. Flags: `0` fluid, `1` solid, `2` sponge, `3` fluid next to
  the wall, `4` sponge next to the wall. The distance is the signed distance to the body in cells
  (positive in the fluid). Because it mixes an integer and a float, this buffer cannot be made with
  `write_buffer`; it must come from the kernel. Its `spongeMask` input is one `i32` per cell: `2`
  marks a sponge cell, anything else is fluid. Solid cells come only from the brick.
- **Grid placement over a brick.** Cell `(ix, iy, iz)` has its centre at
  `gridOrigin + (ix + 0.5, iy + 0.5, iz + 0.5) * dxPhys`, in the brick's own length unit. `dxPhys`
  is the size of one cell in that unit.
- **`staticCtx`** is a tuple that contains a buffer, so it is passed as two inputs:
  `"staticCtx.0"` is the id of the flag buffer (`bcGrid`) or geometry buffer, and `"staticCtx.1"` is
  the value `[dims, [nu0, [[sigmaHrr, {"re": cVreman, "im": cWale}], [uInf, spongeRate]]]]` with
  `uInf` as `{"x": .., "y": .., "z": ..}`.
  - `sigmaHrr`, 0 to 1, blends the stress used in the collision: 1 takes it from the populations,
    0 from finite differences of velocity. The validation runs use 0.98.
  - `cVreman` and `cWale` scale the two subgrid models; the eddy viscosity is their weighted sum.
    Use `(0.036, 0)` for Vreman, `(0, 0.105625)` for WALE, `(0, 0)` for no subgrid model.
  - `spongeRate`: the validation runs use 0.28 over a 4-cell outlet zone and 0.08 over 10 cells.
- **Velocity gradient (`gradU`)** is `{"r0": .., "r1": .., "r2": ..}`, each a `{x, y, z}`: `r0` is
  the change of the velocity vector per cell along `x`, `r1` along `y`, `r2` along `z`. So
  `r1.x` is `d(u.x)/dy`.
- **One cell's populations as a value (`c19`)** is
  `[f0, [{"x": A, "y": A, "z": A}, {"x": {"p": D, "m": D}, "y": {"p": D, "m": D}, "z": {"p": D, "m": D}}]]`.
  Each `A` and `D` is `{"re": .., "im": ..}` holding a direction and its opposite, in the order of
  the list above (so the first object is `+x`/`-x`, `+y`/`-y`, `+z`/`-z`).
- **Brick inputs** (`pool`, `slots`, `coarse`, `brickDims`, `brickGeom`, `pose`) are the buffers
  and values returned by `load_sdf_brick` as `buffers.pool`, `buffers.slots`, `buffers.coarse`,
  `dims` and `geom`. In `pose`, `quat` is `{"wx": {"re": w, "im": x}, "yz": {"re": y, "im": z}}`
  and a grid point `p` is looked up in the brick at `pivot + R^T (p - cg)`; the identity pose is
  `cg = pivot = 0`, `quat` with `w = 1`, `demihullOffset = 0`.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `les0_sdf_two_level_geom` | setup, SDF bodies | Samples a two-level SDF brick at every cell centre and returns the geometry buffer `(flag, distance in cells)`. Inputs: brick, `pose`, `dims`, `gridOrigin`, `dxPhys`, `spongeMask`. Run once, and again whenever the body moves. |
| `les0_sdf_two_level_craft_geom` | setup, SDF bodies | The same, with up to 4 analytic H105 foils or struts combined with the brick hull. `foils` is an array of exactly 4 records; a record with `active: false` is ignored. |
| `les4_sdf_d3q19_les_step` | time step, SDF bodies | One step: streaming, curved-wall boundary on the cells next to the body with a wall model for the unresolved boundary layer, collision with the subgrid model, sponge. Inputs `stateGrid`, `staticCtx.0` = geometry buffer, `staticCtx.1`. |
| `les5_sdf_diagnostics` | diagnostics, SDF bodies | Returns `(((mass, {re: kinetic energy, im: max nuSgs/nu0}), momentum), force)` summed over non-solid cells. `force` is the force of the fluid on the body for the state given; the fluid loses exactly that much momentum over the next step. |
| `les4_d3q19_les_step` | time step, block bodies | One step with whole-cell solids. Inputs `stateGrid`, `staticCtx.0` = `bcGrid`, `staticCtx.1`. Use it for periodic boxes and box-shaped obstacles. |
| `les5_flow_diagnostics` | diagnostics, block bodies | Returns `((mass, {re: kinetic energy, im: max nuSgs/nu0}), momentum)` summed over non-solid cells of `bcGrid`. No force output. |
| `les1_d3q19_moments_eq` | single cell | Density and velocity of one set of populations, and the equilibrium populations for them: `((rho, u), feq)`. Use it to check a hand-built state. |
| `les2_vreman_wale_sgs` | single cell | Subgrid eddy viscosity for one velocity gradient: `({re: Vreman per unit constant, im: WALE per unit constant}, nuSgs)` with `sgsWeights = {"re": cVreman, "im": cWale}`. |
| `les3_hrr_d3q19_collide` | single cell | The collision for one cell: `({re: omega, im: nuSgs}, populations after collision)`. `colCfg` is `[nu0, [sigmaHrr, {"re": cVreman, "im": cWale}]]`. |

## Pipeline

With an SDF body:

1. Get the brick with `load_sdf_brick` (pass the name of a brick the user has opened; see
   `stage_info`). Choose `dims`, `dxPhys` and `gridOrigin` so the grid covers the body with room
   around it.
2. Write a `spongeMask` (`i32`, `N`) with 2 in the inflow and outflow zones and 0 elsewhere, and
   a second one with 2 everywhere for initialization.
3. Run `les0_sdf_two_level_geom` twice: once with the all-2 mask (initialization geometry) and
   once with the real mask (run geometry).
4. Allocate the state (`f32`, `23*N`). Run `les4_sdf_d3q19_les_step` once with the initialization
   geometry, `spongeRate = 1` and `uInf` set to the free-stream velocity.
5. Step with the run geometry and the real `spongeRate`. Put many steps in one `run_batch`.
6. Every so often call `les5_sdf_diagnostics`. A drag coefficient is
   `force.x / (0.5 * U^2 * A)` with the frontal area `A` in cells^2.

With block bodies the steps are the same without step 3: write `bcGrid` directly (and an all-2
copy for initialization), and use `les4_d3q19_les_step` and `les5_flow_diagnostics`.

In both cases pass `"out": {"out": <state id>}` so the result lands in your `f32` buffer. Naming the
input buffer as the output is safe: the kernel reads the old contents and the new contents replace
them when it finishes.

## Worked example

Three single-cell checks first. The populations given are the equilibrium for density 1 and
velocity `(0.05, 0, 0)`, so `les1_d3q19_moments_eq` must return exactly that. A pure shear
(`d(u.x)/dy` only) is laminar, and both subgrid models must return zero eddy viscosity for it.
With `nu0 = 0.01` the collision rate is `1 / (3*0.01 + 0.5) = 1.88679`.

Then a `4 x 4 x 8` periodic box (128 cells) is started at uniform velocity 0.05 with the sponge
method. Mass is 128, momentum `128 * 0.05 = 6.4`, kinetic energy `0.5 * 128 * 0.05^2 = 0.16`. A
uniform flow with no body must stay exactly as it is, so three more steps leave all three unchanged.

Last, the same box with a plate from an SDF brick: solid for `|z - 4| < 1`, which is the two cell
layers `iz` = 3 and 4, spanning the box in `x` and `y`. The geometry flags along `z` are
`0, 0, 3, 1, 1, 3, 0, 0`. That leaves 96 fluid cells: mass 96 and momentum `96 * 0.05 = 4.8`. The
flow is started impulsively along the plate, so in the first step each of the 32 cells touching
the plate hands it the momentum of the populations heading into the wall, `0.05 / 3` per cell: a
drag of `32 * 0.05 / 3 = 0.5333`. After one step the fluid momentum has dropped by that amount, to
4.2667.

```json lamp-example
[
  {"note": "Equilibrium populations for rho = 1, u = (0.05, 0, 0): moments must come back.",
   "tool": "run_kernel",
   "arguments": {"bundle": "les", "kernel": "les1_d3q19_moments_eq", "inputs": {"c19":
     [0.33208333, [
       {"x": {"re": 0.06430556, "im": 0.04763889}, "y": {"re": 0.05534722, "im": 0.05534722},
        "z": {"re": 0.05534722, "im": 0.05534722}},
       {"x": {"p": {"re": 0.03215278, "im": 0.02381944}, "m": {"re": 0.03215278, "im": 0.02381944}},
        "y": {"p": {"re": 0.03215278, "im": 0.02381944}, "m": {"re": 0.03215278, "im": 0.02381944}},
        "z": {"p": {"re": 0.02767361, "im": 0.02767361}, "m": {"re": 0.02767361, "im": 0.02767361}}}]]}},
   "expect": {"outputs.out._1._1": {"approx": 1.0, "rel": 1e-5},
              "outputs.out._1._2.x": {"approx": 0.05, "rel": 1e-4},
              "outputs.out._1._2.y": {"approx": 0.0, "abs": 1e-6},
              "outputs.out._2._1": {"approx": 0.33208333, "rel": 1e-5}}},

  {"note": "Pure shear d(u.x)/dy = 0.001: zero eddy viscosity from both models.",
   "tool": "run_kernel",
   "arguments": {"bundle": "les", "kernel": "les2_vreman_wale_sgs", "inputs": {
     "gradU": {"r0": {"x": 0, "y": 0, "z": 0}, "r1": {"x": 0.001, "y": 0, "z": 0},
               "r2": {"x": 0, "y": 0, "z": 0}},
     "sgsWeights": {"re": 0.036, "im": 0.105625}}},
   "expect": {"outputs.out._2": {"approx": 0.0, "abs": 1e-9}}},

  {"note": "Collision rate for nu0 = 0.01 with no subgrid model.",
   "tool": "run_kernel",
   "arguments": {"bundle": "les", "kernel": "les3_hrr_d3q19_collide", "inputs": {"c19":
     [0.33208333, [
       {"x": {"re": 0.06430556, "im": 0.04763889}, "y": {"re": 0.05534722, "im": 0.05534722},
        "z": {"re": 0.05534722, "im": 0.05534722}},
       {"x": {"p": {"re": 0.03215278, "im": 0.02381944}, "m": {"re": 0.03215278, "im": 0.02381944}},
        "y": {"p": {"re": 0.03215278, "im": 0.02381944}, "m": {"re": 0.03215278, "im": 0.02381944}},
        "z": {"p": {"re": 0.02767361, "im": 0.02767361}, "m": {"re": 0.02767361, "im": 0.02767361}}}]],
     "gradU": {"r0": {"x": 0, "y": 0, "z": 0}, "r1": {"x": 0, "y": 0, "z": 0},
               "r2": {"x": 0, "y": 0, "z": 0}},
     "colCfg": [0.01, [0.98, {"re": 0, "im": 0}]]}},
   "expect": {"outputs.out._1.re": {"approx": 1.8867925, "rel": 1e-5},
              "outputs.out._1.im": {"approx": 0.0, "abs": 1e-9}}},

  {"note": "4 x 4 x 8 box. State: 23 floats per cell, zero-filled.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 2944}, "save": {"state": "id"}},
  {"note": "Flags: all fluid (zeros as allocated), and an all-sponge copy for initialization.",
   "tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 128}, "save": {"fluid": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 128}, "save": {"sponge": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$sponge", "values": [
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]}},

  {"note": "Initialize: every cell is sponge with rate 1, so every cell becomes equilibrium at uInf.",
   "tool": "run_kernel",
   "arguments": {"bundle": "les", "kernel": "les4_d3q19_les_step", "inputs": {
     "stateGrid": "$state", "staticCtx.0": "$sponge",
     "staticCtx.1": [[4, [4, 8]], [0.05, [[0.98, {"re": 0, "im": 0}],
                                         [{"x": 0.05, "y": 0, "z": 0}, 1.0]]]]},
     "out": {"out": "$state"}},
   "expect": {"faultBits": 0}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "les", "kernel": "les5_flow_diagnostics",
                 "inputs": {"stateGrid": "$state", "bcGrid": "$fluid", "nu0": 0.05}},
   "expect": {"outputs.out._1._1": {"approx": 128.0, "rel": 1e-5},
              "outputs.out._1._2.re": {"approx": 0.16, "rel": 1e-4},
              "outputs.out._2.x": {"approx": 6.4, "rel": 1e-4}}},

  {"note": "Three steps with all cells fluid and no sponge. Uniform flow must not change.",
   "tool": "run_batch", "arguments": {"calls": [
    {"bundle": "les", "kernel": "les4_d3q19_les_step", "inputs": {
       "stateGrid": "$state", "staticCtx.0": "$fluid",
       "staticCtx.1": [[4, [4, 8]], [0.05, [[0.98, {"re": 0, "im": 0}],
                                           [{"x": 0, "y": 0, "z": 0}, 0.0]]]]},
     "out": {"out": "$state"}},
    {"bundle": "les", "kernel": "les4_d3q19_les_step", "inputs": {
       "stateGrid": "$state", "staticCtx.0": "$fluid",
       "staticCtx.1": [[4, [4, 8]], [0.05, [[0.98, {"re": 0, "im": 0}],
                                           [{"x": 0, "y": 0, "z": 0}, 0.0]]]]},
     "out": {"out": "$state"}},
    {"bundle": "les", "kernel": "les4_d3q19_les_step", "inputs": {
       "stateGrid": "$state", "staticCtx.0": "$fluid",
       "staticCtx.1": [[4, [4, 8]], [0.05, [[0.98, {"re": 0, "im": 0}],
                                           [{"x": 0, "y": 0, "z": 0}, 0.0]]]]},
     "out": {"out": "$state"}}]},
   "expect": {"faultBits": 0}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "les", "kernel": "les5_flow_diagnostics",
                 "inputs": {"stateGrid": "$state", "bcGrid": "$fluid", "nu0": 0.05}},
   "expect": {"outputs.out._1._1": {"approx": 128.0, "rel": 1e-5},
              "outputs.out._1._2.re": {"approx": 0.16, "rel": 1e-4},
              "outputs.out._2.x": {"approx": 6.4, "rel": 1e-4},
              "outputs.out._2.z": {"approx": 0.0, "abs": 1e-4}}},

  {"note": "Plate |z - 4| < 1 as a coarse-only brick: distance z - 5, mirrored about z = 4. The 4x4x4 coefficient lattice has z positions 0, 4, 8, 12.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 64}, "save": {"coarse": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$coarse", "values": [
    -5, -1, 3, 7, -5, -1, 3, 7, -5, -1, 3, 7, -5, -1, 3, 7,
    -5, -1, 3, 7, -5, -1, 3, 7, -5, -1, 3, 7, -5, -1, 3, 7,
    -5, -1, 3, 7, -5, -1, 3, 7, -5, -1, 3, 7, -5, -1, 3, 7,
    -5, -1, 3, 7, -5, -1, 3, 7, -5, -1, 3, 7, -5, -1, 3, 7]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 8}, "save": {"pool": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1}, "save": {"slots": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$slots", "values": [-1]}},

  {"note": "Initialization geometry (all sponge). The result is kept as an opaque buffer id.",
   "tool": "run_kernel",
   "arguments": {"bundle": "les", "kernel": "les0_sdf_two_level_geom", "inputs": {
     "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
     "brickDims": {"nx": 1, "ny": 1, "nz": 1, "blockSize": 0, "bdx": 1, "bdy": 1, "bdz": 1,
                   "cnx": 2, "cny": 2, "cnz": 2, "symAxis": 2},
     "brickGeom": {"fineOrigin": {"x": 0, "y": 0, "z": 0}, "fineSpacing": {"x": 1, "y": 1, "z": 1},
                   "coarseOrigin": {"x": 0, "y": 0, "z": 4},
                   "coarseSpacing": {"x": 4, "y": 4, "z": 4}, "symValue": 4},
     "pose": {"cg": {"x": 0, "y": 0, "z": 0}, "pivot": {"x": 0, "y": 0, "z": 0},
              "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}}, "demihullOffset": 0},
     "dims": [4, [4, 8]], "gridOrigin": {"x": 0, "y": 0, "z": 0}, "dxPhys": 1.0,
     "spongeMask": "$sponge"}},
   "save": {"geomInit": "outputs.out"}, "expect": {"faultBits": 0}},

  {"note": "Run geometry (no sponge), sent into an i32 buffer of 2 values per cell so the flags can be read.",
   "tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 256}, "save": {"geom": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "les", "kernel": "les0_sdf_two_level_geom", "inputs": {
     "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
     "brickDims": {"nx": 1, "ny": 1, "nz": 1, "blockSize": 0, "bdx": 1, "bdy": 1, "bdz": 1,
                   "cnx": 2, "cny": 2, "cnz": 2, "symAxis": 2},
     "brickGeom": {"fineOrigin": {"x": 0, "y": 0, "z": 0}, "fineSpacing": {"x": 1, "y": 1, "z": 1},
                   "coarseOrigin": {"x": 0, "y": 0, "z": 4},
                   "coarseSpacing": {"x": 4, "y": 4, "z": 4}, "symValue": 4},
     "pose": {"cg": {"x": 0, "y": 0, "z": 0}, "pivot": {"x": 0, "y": 0, "z": 0},
              "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}}, "demihullOffset": 0},
     "dims": [4, [4, 8]], "gridOrigin": {"x": 0, "y": 0, "z": 0}, "dxPhys": 1.0,
     "spongeMask": "$fluid"},
     "out": {"out": "$geom"}},
   "expect": {"faultBits": 0}},
  {"note": "Flags are the even values. Along z in the first column: 0, 0, 3, 1, 1, 3, 0, 0.",
   "tool": "read_buffer", "arguments": {"id": "$geom", "count": 16},
   "expect": {"values.0": 0, "values.4": 3, "values.6": 1, "values.8": 1, "values.10": 3,
              "values.14": 0}},

  {"note": "Start the flow at u = (0.05, 0, 0) around the plate.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 2944}, "save": {"flow": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "les", "kernel": "les4_sdf_d3q19_les_step", "inputs": {
     "stateGrid": "$flow", "staticCtx.0": "$geomInit",
     "staticCtx.1": [[4, [4, 8]], [0.05, [[0.98, {"re": 0, "im": 0}],
                                         [{"x": 0.05, "y": 0, "z": 0}, 1.0]]]]},
     "out": {"out": "$flow"}},
   "expect": {"faultBits": 0}},
  {"note": "Mass and momentum of the 96 fluid cells, and the impulsive-start drag on the plate.",
   "tool": "run_kernel",
   "arguments": {"bundle": "les", "kernel": "les5_sdf_diagnostics",
                 "inputs": {"stateGrid": "$flow", "geomGrid": "$geom", "dims": [4, [4, 8]],
                            "nu0": 0.05}},
   "expect": {"outputs.out._1._1._1": {"approx": 96.0, "rel": 1e-5},
              "outputs.out._1._2.x": {"approx": 4.8, "rel": 1e-4},
              "outputs.out._2.x": {"approx": 0.53333, "rel": 1e-3},
              "outputs.out._2.z": {"approx": 0.0, "abs": 1e-5}}},

  {"note": "One step. The fluid has lost exactly the momentum the plate received.",
   "tool": "run_kernel",
   "arguments": {"bundle": "les", "kernel": "les4_sdf_d3q19_les_step", "inputs": {
     "stateGrid": "$flow", "staticCtx.0": "$geom",
     "staticCtx.1": [[4, [4, 8]], [0.05, [[0.98, {"re": 0, "im": 0}],
                                         [{"x": 0, "y": 0, "z": 0}, 0.0]]]]},
     "out": {"out": "$flow"}},
   "expect": {"faultBits": 0}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "les", "kernel": "les5_sdf_diagnostics",
                 "inputs": {"stateGrid": "$flow", "geomGrid": "$geom", "dims": [4, [4, 8]],
                            "nu0": 0.05}},
   "expect": {"outputs.out._1._1._1": {"approx": 96.0, "rel": 1e-5},
              "outputs.out._1._2.x": {"approx": 4.26668, "rel": 1e-4}}}
]
```

## Viewing results

- The state has 23 values per cell and `open_view_field` needs one scalar (or one 3-vector) per
  cell, so copy the field out first. For velocity, read the state with `read_buffer` and keep
  values 19, 20 and 21 of every 23, then `write_buffer` them into a `vec3f32`-sized `f32` buffer
  of length `3*N`. `read_buffer` returns at most 64 KB per call (about 700 cells of state), so
  read in pieces with `element_offset` and `count`, or `save_buffer` the state and slice the file.
- Speed: `open_view_field(buffer=<velocity>, dims=[nx, ny, nz], components=3, layout='xyz',
  component='magnitude', colormap='turbo')`. `layout='xyz'` matches this bundle's cell order.
- Body geometry: send the geometry into an `i32` buffer of length `2*N` as in the example; the
  flags are the even values.
- History: call the diagnostics kernel every few hundred steps and plot kinetic energy or `force.x`
  against step number with `open_view_plot` or `append_plot_points`.
- The SDF body itself can be rendered from the same brick buffers with the `sdf_raymarch` bundle.

## Pitfalls

- **A zero-filled state is not a fluid at rest.** It has zero density everywhere. Initialize with
  the sponge step (or write equilibrium populations and the velocity slots) before stepping.
- **Lattice units, not SI.** `nu0 = 1e-6` is not water; it is whatever gives your Reynolds number
  at the chosen lattice speed. A lattice speed above about 0.1 breaks the low-Mach assumption.
- **Equilibrium start of a sheared flow.** Populations at equilibrium carry no viscous stress, so
  the first 5 or so steps of a sheared flow lose energy about 30 % faster than the viscosity
  implies. After that a sine shear wave of wavenumber `k` decays in kinetic energy at
  `2 * nu0 * k^2` per step to within 1 %. Discard the first steps when measuring.
- **Everything wraps.** There are no walls at the edges of the grid. Flow leaving one side
  re-enters the other unless sponge zones reset it; a wake that reaches the outlet without a
  sponge comes back in at the inlet.
- **The geometry buffer cannot be written by hand** and auto-allocated struct buffers cannot be
  read (`read_buffer does not support inline unpacking for dtype 'Tuple2'`). Use the kernel output
  directly as `staticCtx.0`, or send it into an `i32` buffer of length `2*N` to inspect the flags.
- **`staticCtx` is two inputs.** Passing a single `"staticCtx"` key fails; use `"staticCtx.0"` and
  `"staticCtx.1"`.
- **Force is in lattice units** and is for the given state, not an average. Unsteady wakes need
  the force averaged over many steps.
- **Block bodies are staircases.** `les4_d3q19_les_step` treats a body as whole cells, which is
  only accurate for boxes aligned with the grid. Use the SDF path for hulls and foils.
- **Thin grids.** A dimension of 1 is allowed and makes the flow uniform in that direction.
