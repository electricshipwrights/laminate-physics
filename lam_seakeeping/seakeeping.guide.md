---
title: Two-Phase Seakeeping Wave Tank
category: 2-Phase & Viscous CFD
summary: Water-and-air viscous flow around a rigid craft in a wave tank on a uniform or stretched grid, with a wave maker, beaches, forward speed, and force and moment output for 6-DOF motion.
---

# Two-Phase Seakeeping Wave Tank (`seakeeping`)

`seakeeping` steps an incompressible flow of water and air on a uniform grid of cubic cells around
a rigid craft. The craft is an analytic hull or a two-level SDF brick, optionally with up to four
foils. The tank can have a wave maker, absorbing beaches, a uniform stream that stands for forward
speed, and regular or irregular waves. One time step is a chain of four kernels, and
`sk6_forces_moments` returns the force and moment of the fluid on the craft. The bundle does not
move the craft: the caller integrates the rigid-body motion and passes each new pose and velocity
in `cfg`. For differentiable time-domain 6-DOF seakeeping with a built-in 6-DOF integrator and
`@grad` shape gradients, use the `hullwave_grad_td` bundle. The `*_stretched_*` kernels run the
same step on a grid whose cell widths vary along each axis.

## Conventions

- **Units and axes.** SI units. `z` is up and gravity is 9.81 m/s^2 toward `-z`. The still water
  level is `z = 0`: the beaches and the wave maker assume it. The grid travels with the craft, so
  the water flows past it toward `+x` at speed `uInf`. Point the bow toward `-x`.
- **Fluids.** Density is `1.2 + 998.8 * alpha` kg/m^3 and viscosity `1.8e-5 + 0.000982 * alpha`
  Pa s, where `alpha` is the water volume fraction of a cell (1 water, 0 air). These are fixed.
- **Grid.** `N = nx * ny * nz` cubic cells of side `dx`. Cell `(ix, iy, iz)` has index
  `(ix * ny + iy) * nz + iz`, so `iz` runs fastest. The `dims` input is `[nx, [ny, nz]]`. You write
  the cell-centre positions yourself; they must lie on a lattice of spacing `dx` along the axes.
  The reference tanks put a cell face at `z = 0`.
- **The grid wraps around.** Every neighbour lookup is periodic in all three directions: the cell
  after `ix = nx - 1` is `ix = 0`, and the same in `y` and `z`. Close the tank with wall cells, the
  atmosphere layer and the sponge zones described under `bc`.
- **`grid` buffer.** `f32`, length `17 * N`, 17 values per cell in this order:

  | # | Name | Unit | Meaning |
  |---|---|---|---|
  | 0 | `alpha` | - | Water volume fraction, 0 to 1. |
  | 1 | `nuT` | m^2/s | Turbulent viscosity state. The reference drivers start it at `1e-5` in fluid cells. |
  | 2 | `bc` | - | Cell type code, see below. Never changed by the kernels. |
  | 3 | `phi` | m | Signed distance to the craft surface, positive in the fluid. Written by `sk0_*`. |
  | 4 | `chi` | - | Solid fraction: 1 where `phi <= -epsSdf`, 0.5 at the surface, 0 where `phi >= epsSdf`. Written by `sk0_*`. |
  | 5-7 | `x, y, z` | m | Cell centre. Never changed by the kernels. |
  | 8-10 | `u, v, w` | m/s | Velocity. |
  | 11 | `pRgh` | Pa | Pressure without its hydrostatic part: the pressure is `pRgh - rho * 9.81 * z`. It is 0 everywhere in still water. |
  | 12 | `pPrev` | Pa | Previous pressure, solver state. Start it equal to `pRgh`. |
  | 13 | `rhs` | - | Right-hand side of the pressure equation, solver scratch. Start at 0. |
  | 14-16 | `openX, openY, openZ` | - | Open fraction (0 to 1) of the cell's `+x`, `+y` and `+z` face. Written by `sk0_*`. |

- **Stretched grid (`grid` in every `*_stretched_*` kernel).** `f32`, length `20 * N`: the 17
  values above, then the cell's own widths `dx, dy, dz` (m) as values 17-19. The grid is
  rectilinear: `dx` depends only on `ix`, `dy` only on `iy`, `dz` only on `iz`, and the centres in
  values 5-7 must agree with the widths. The kernels never change the widths. Keep `z = 0` on a
  cell face. The repository's grid generator keeps neighbouring widths within a ratio of 1.15.
  For these kernels `dx` in `cfg` is a reference width, for which the validation runs pass the
  width of the finest cells, and the `chi` band of a cell is `epsSdf` times its smallest width
  divided by that reference.
- **`bc` codes.**

  | Value | Cell type |
  |---|---|
  | `0` | Interior fluid cell (water or air). |
  | `0 < bc <= 1` | Wave-maker zone with weight `bc`. Every step the velocity, `alpha` and pressure are blended toward the incident wave plus the stream `uInf`; weight 1 replaces them. |
  | `-1 <= bc < 0` | Beach zone with weight `-bc`. Every step the cell is blended toward still water at `z = 0` moving at `(uInf, 0, 0)`. |
  | `-1.25` | Solid wall, no flow through it (any value from -1.75 to -1.125). |
  | `-2` | Open atmosphere, held at `pRgh = 0` (any value below -1.75). |

  The reference tanks use a wall layer at `iz = 0` (the bed) and an atmosphere layer at
  `iz = nz - 1`, with air cells between the water and the atmosphere. Their head-sea channel has
  the wave maker at low `x` (`bc = 1` for `ix <= 3`, then `((28 - ix) / 24)^2` down to 0 at
  `ix = 28`) and a beach at high `x` (weight `((ix - (nx - 33)) / 29)^2` over 28 cells, then 1 for
  the last 4). Their basin has a frame of the same kind on all four sides, 16 cells wide in `x` and
  12 in `y`. A side without wall or sponge cells wraps around to the opposite side.
- **`cfg`.** One nested value with 31 numbers, passed to every kernel:

  ```
  [[[{"re": dt, "im": dx}, [{"re": uInf, "im": cAlpha}, {"re": omegaJ, "im": betaHb}]],
    [[[waveAmp, {"re": kx, "im": ky}], {"re": omega0, "im": phase}], waterDepth]],
   [[[{"re": L, "im": B}, {"re": T, "im": F}], {"re": chine, "im": epsSdf}],
    [[cg, [{"re": qw, "im": qx}, {"re": qy, "im": qz}]], [vCg, omega]]]]
  ```

  `cg`, `vCg` and `omega` are `{"x": .., "y": .., "z": ..}`.
  - `dt` (s), `dx` (m): time step and cell size.
  - `uInf` (m/s): speed of the stream toward `+x`, the forward speed of the craft.
  - `cAlpha`: interface-sharpening weight from 0 to 1 used by `sk5_vof_vel_step`. The reference
    runs use 1.
  - `omegaJ`, `betaHb`: relaxation factors of the legacy Jacobi solver. The multigrid and PCG
    solvers use `(1 + betaHb) * omegaJ` to scale the pressure blending in sponge cells. Use the
    reference values 0.78 and 0.42.
  - `waveAmp` (m), `kx`, `ky` (rad/m), `omega0` (rad/s), `phase` (rad): the regular incident wave.
    Its surface height is `waveAmp * cos(kx * x + ky * y - phase)` plus a second-order Stokes
    term. `omega0` is the wave frequency in still water; compute it from
    `omega0^2 = 9.81 * k * tanh(k * waterDepth)`, with `k` the length of `(kx, ky)`. The kernels
    do not check it. `waveAmp = 0` means no regular wave.
  - `waterDepth` (m): distance from the bed surface to `z = 0`, used by the wave formulas.
  - `L`, `B`, `T`, `F` (m), `chine`: the analytic hull of `sk0_sdf_hull` (length, beam, draft,
    freeboard, section shape). The other `sk0_*` kernels ignore them.
  - `epsSdf` (m): half-width of the smooth band of `chi`. The reference runs use `0.85 * dx`.
  - `cg` (m): where the craft's reference point is in the tank. Moments are taken about it.
  - `qw, qx, qy, qz`: unit quaternion that rotates craft axes to tank axes. `(1, 0, 0, 0)` is no
    rotation and `(cos(a/2), sin(a/2), 0, 0)` rolls the craft by `a` about the tank `x` axis by
    the right-hand rule.
  - `vCg` (m/s), `omega` (rad/s): velocity of the reference point and angular velocity, both in
    tank axes. The craft surface moves the fluid with velocity `vCg + omega x (r - cg)`.
- **Time-dependent waves.** The kernels do not know the time. Before each step set
  `phase = (omega0 + kx * uInf) * t`, the encounter frequency times the time, in `cfg` and in
  every `sea` component (add a constant per component for random phases).
- **`sea`.** `[enable, [c0, .., c31]]` with exactly 32 components
  `[[amp, {"re": kx, "im": ky}], {"re": omega0, "im": phase}]`, the same quantities as the regular
  wave. `enable > 0.5` adds every component with `amp != 0` to the incident wave. Components are
  added linearly. For no irregular sea pass `enable = 0` and 32 zero components.
- **Craft geometry.** Craft coordinates `p` map to tank coordinates `cg + R(q) p`, so the origin
  of the craft coordinates is the point that sits at `cg`.
  - `sk0_sdf_hull`: half-breadth `(B / 2) * (1 - (2x / L)^2) * f(z)` for `-L/2 <= x <= L/2` and
    `-T <= z <= F`, where `f = 1` above `z = 0` and below it
    `f = (1 - chine) * (1 - s^2) + chine * (1 - s)` with `s = -z / T`. `chine = 0` is a Wigley
    hull. The origin is amidships on the design waterline.
  - `sk0_sdf_two_level_hull`, `sk0_sdf_two_level_craft`: a two-level SDF brick, `pool` (`f32`),
    `slots` (`i32`), `coarse` (`f32`), `brickDims` and `brickGeom`, as produced by `load_sdf_brick`,
    `provide_from_file` or the `sdf_mesh_bake` bundle, whose guide gives the layout. The brick
    origin sits at `cg`. To use another reference point `c`, subtract `c` from `fineOrigin` and
    `coarseOrigin` in `brickGeom`.
  - `demiOff` (m): with a half brick mirrored in `y` (`symAxis = 1`), a value above 0 gives a
    catamaran with hulls centred on `y = +demiOff` and `y = -demiOff` in craft coordinates. It is
    ignored for a brick with `symAxis = -1`.
  - `foils`: exactly 4 entries of the foil record used by `sdf_raymarch`; its guide lists the
    fields. An entry with `active: false` is ignored and may be all zeros. Active foils are in
    craft coordinates and move with the craft.
- **Other buffers.** `kw` for `sk2_mom_sst_predict`, `sk2_stretched_mom_sst_predict` and
  `sk2_stretched_mom_sst_visc`: `f32`, length `2 * N`, the turbulence energy `k` (m^2/s^2) and
  frequency `omega` (1/s) of each cell. Start with zeros; the kernel fills in free-stream values.
  `s1..s4` for `sk4_prgh_mg` and `sk4_stretched_prgh_mg`: zero `i32` buffers that only carry the
  sizes of the coarser grids. Halve each of `nx, ny, nz`, rounding up, once for `s1`, twice for
  `s2`, and so on; the length is the product. For 160 x 32 x 20 the lengths are 12800, 1600, 240
  and 40.
- **Outputs.** Pass `"out": {"out": "<grid id>"}` so the result is written back into your `f32`
  buffer. Naming the input buffer as the output is safe. Without `out` the result is a new buffer
  with a struct element type, which `read_buffer`, `buffer_stats` and `open_view_field` reject.
  `sk2_mom_sst_predict`, `sk2_stretched_mom_sst_predict` and `sk2_stretched_mom_sst_visc` have two
  outputs, `out_0` (grid) and `out_1` (`kw`).
- **`sk6_forces_moments` result.**
  `{"_1": {"re": waterVol, "im": kinEnergy}, "_2": {"_1": F, "_2": M}}`. `waterVol` (m^3) is the
  water volume in fluid cells and `kinEnergy` (J) the kinetic energy of water and air. `F` (N) is
  the force of the fluid on the craft in tank axes: pressure, buoyancy and wall friction. `M`
  (N m) is its moment about `cg`. The weight of the craft is not included.
- **`sk6_cfl_diag` result.**
  `{"_1": {"re": maxCo, "im": maxUWater}, "_2": {"_1": {"re": maxUAir, "im": velClipHits},
  "_2": {"re": vofClipHits, "im": maxFaceCo}}}`. `maxCo` is the largest `|velocity component| *
  dt / dx`. `maxUWater` and `maxUAir` (m/s) are the largest velocity components in cells with
  `alpha >= 0.5` and `alpha < 0.5`. `velClipHits` counts velocity components at the limit
  `2.5 * dx / dt`. `vofClipHits` counts faces whose Courant number is above 2.64, and `maxFaceCo`
  is the largest face Courant number.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `sk0_sdf_hull` | 1 | Writes `phi`, `chi` and `open` for the analytic hull in `cfg`. Inputs `grid`, `dims`, `cfg`. |
| `sk0_sdf_two_level_hull` | 1 | The same for a two-level SDF brick. Inputs `grid`, `pool`, `slots`, `coarse`, `brickDims`, `brickGeom`, `demiOff`, `cfg`; no `dims`. |
| `sk0_sdf_two_level_craft` | 1 | The same for a brick plus up to 4 foils (extra input `foils`). |
| `sk2_mom_sst_predict` | 2 | Momentum predictor with the k-omega SST turbulence model and a wall law on the craft. Inputs `grid`, `kw`, `dims`, `cfg`, `sea`; outputs `out_0`, `out_1`. |
| `sk2_mom_sa_predict` | 2, optional | Momentum predictor with a one-equation turbulence model and no `kw` buffer. Cheaper; the repository recommends it only for attached flow, and the SST kernel for irregular seas and separating flow. |
| `sk3_prgh_rhs_init` | 3 | Builds the right-hand side of the pressure equation from the predicted velocity. |
| `sk4_prgh_mg` | 4 | Solves the pressure equation with a 5-level multigrid (three V-cycles). Extra inputs `s1..s4`. |
| `sk4_prgh_poisson_pcg` | 4, optional | Solves the same equation with multigrid-preconditioned conjugate gradients to a tolerance of 5e-7 (at most 150 iterations). No extra inputs. |
| `sk5_vof_vel_step` | 5 | Moves the water (`alpha`) with 2 to 16 sub-steps chosen from the face Courant number, then corrects the velocity with the new pressure. |
| `sk6_forces_moments` | diagnostic | Water volume, kinetic energy, and force and moment on the craft. Inputs `grid`, `dims`, `cfg`. |
| `sk6_cfl_diag` | diagnostic | Courant numbers, largest speeds and the two clip counters. Inputs `grid`, `dims`, `cfg`. |
| `sk0_sdf_stretched_two_level_hull` | 1, stretched | `sk0_sdf_two_level_hull` for the 20-value grid, with the same inputs. |
| `sk2_stretched_mom_sst_predict` | 2, stretched | `sk2_mom_sst_predict` for the 20-value grid. Inputs `grid`, `kw`, `dims`, `cfg`, `sea`; outputs `out_0`, `out_1`. |
| `sk2_stretched_mom_sst_hybrid_predict` | 2, stretched, optional | Stage-2 hybrid `sk2_stretched_mom_sst_predict` pairing smooth 5x5 cut-cell apertures with fluid-side stretched GCIBM wall shear (trilinear outer probe) and free-surface-blended QUICK/LUST momentum. Pair with `sk6_stretched_forces_moments_hybrid`. Inputs `grid`, `kw`, `dims`, `cfg`, `sea`; outputs `out_0`, `out_1`. |
| `sk2_stretched_mom_sa_predict` | 2, stretched, optional | `sk2_mom_sa_predict` for the 20-value grid. |
| `sk3_stretched_prgh_rhs_init` | 3, stretched | `sk3_prgh_rhs_init` for the 20-value grid. |
| `sk4_stretched_prgh_mg` | 4, stretched | `sk4_prgh_mg` for the 20-value grid. Extra inputs `s1..s4`. |
| `sk4_stretched_prgh_poisson_pcg` | 4, stretched, optional | `sk4_prgh_poisson_pcg` for the 20-value grid. |
| `sk5_stretched_vof_vel_step` | 5, stretched | `sk5_vof_vel_step` for the 20-value grid. |
| `sk5_stretched_vel_correct` | stretched, optional | `sk5_vel_correct` for the 20-value grid (last stage when starting with `sk1_stretched_plic_advect`). |
| `sk1_stretched_plic_advect` | stretched, optional | Start-of-step consistent geometric MYC-PLIC transport of `alpha` and momentum on the 20-value grid. |
| `sk2_stretched_mom_sst_visc` | stretched, optional | Viscous, wall-friction and k-omega SST update without velocity advection, used after `sk1_stretched_plic_advect`. Inputs `grid`, `kw`, `dims`, `cfg`, `sea`; outputs `out_0`, `out_1`. |
| `sk6_stretched_forces_moments` | diagnostic, stretched | `sk6_forces_moments` for the 20-value grid. |
| `sk6_stretched_forces_moments_hybrid` | diagnostic, stretched, optional | Exact Newton's 3rd law force and moment counterpart to `sk2_stretched_mom_sst_hybrid_predict` (smooth 5x5 pressure/buoyancy/waterplane + matching fluid-side stretched GCIBM Spalding wall shear). |
| `sk1_plic_advect` | optional | Geometric (PLIC) transport of `alpha` and momentum at the start of a step, for the alternative step order below. |
| `sk2_mom_sa_visc` | optional | Viscous and wall-friction part of the predictor, used after `sk1_plic_advect`. |
| `sk5_vel_correct` | optional | Velocity correction with the new pressure, the last kernel of a step that began with `sk1_plic_advect`. |
| `sk0_sdf_brick_hull` | legacy | Dense single-level brick. Use `sk0_sdf_two_level_hull`. |
| `sk0_sdf_brick_craft` | legacy | Dense single-level multi-part brick. Use `sk0_sdf_two_level_craft`. |
| `sk1a_cicsam_limiters` | legacy | First half of the old split `alpha` transport. Use `sk5_vof_vel_step` or `sk1_plic_advect`. |
| `sk1b_cicsam_advance` | legacy | Second half of the old split `alpha` transport. Use `sk5_vof_vel_step` or `sk1_plic_advect`. |
| `sk4_prgh_poisson` | legacy | One Jacobi sweep of the pressure equation, 5 to 80 times slower to converge. Use `sk4_prgh_mg` or `sk4_prgh_poisson_pcg`. |

Kernels 2 to 5 take `grid`, `dims`, `cfg`, `sea` unless the table says otherwise, and return the
grid.

## Pipeline

1. Write the grid: positions, `bc`, and the starting state. The reference drivers start from
   `alpha = clamp(0.5 - z / dx, 0, 1)` in fluid cells and 0 in wall cells, velocity `(uInf, 0, 0)`
   in fluid and atmosphere cells, `pRgh = pPrev = rhs = 0` and `nuT = 1e-5` in fluid cells.
   `phi`, `chi` and `open` can be 0. Allocate `kw` and `s1..s4`.
2. Stamp the craft with one `sk0_*` kernel. Repeat this only when the pose (`cg`, quaternion)
   changes; with a fixed pose one call before the first step is enough.
3. Step: `sk2_mom_sst_predict`, `sk3_prgh_rhs_init`, `sk4_prgh_mg`, `sk5_vof_vel_step`, each
   writing back into `grid`. Put many steps in one `run_batch`; with waves every step needs its
   own `phase`. To start waves from still water, raise `waveAmp` from 0 over about the first
   second.
4. Every few steps call `sk6_cfl_diag`. Both clip counters must stay 0. Call
   `sk6_forces_moments` for the water volume and the force.
5. For a moving craft, after each step: get `F` and `M`, add the weight and any other outside
   force, integrate the rigid-body equations over `dt` in your own code, write the new `cg`,
   quaternion, `vCg` and `omega` into `cfg`, and run the `sk0_*` kernel again.

The alternative step order with geometric transport is `sk1_plic_advect`, `sk2_mom_sa_visc`,
`sk3_prgh_rhs_init`, `sk4_prgh_mg`, `sk5_vel_correct`. The repository's validation runs use the
order in step 3.

On a stretched grid write the 20-value grid, stamp the craft with
`sk0_sdf_stretched_two_level_hull`, step with `sk2_stretched_mom_sst_predict` (or
`sk2_stretched_mom_sa_predict`), `sk3_stretched_prgh_rhs_init`, `sk4_stretched_prgh_mg`,
`sk5_stretched_vof_vel_step` (or start each step with `sk1_stretched_plic_advect`,
`sk2_stretched_mom_sst_visc`, `sk3_stretched_prgh_rhs_init`, `sk4_stretched_prgh_mg`,
`sk5_stretched_vel_correct`), and read `sk6_stretched_forces_moments`. There is no stretched form
of the analytic hull, the foil craft, or `sk6_cfl_diag`.

Choosing `dt`: the validation tanks use `dx = 0.05` m and `dt = 0.005` s at speeds near 1 m/s
(Courant number 0.11), and the high-speed checks run 10 and 15 m/s at Courant numbers 0.45 and
0.65. The velocity correction limits every velocity component to `2.5 * dx / dt`, and
`sk6_cfl_diag` counts the components at that limit.

## Worked example

A closed tank of 4 x 2 x 6 cells with `dx = 0.1` m and `dt = 0.005` s. From the bottom the layers
are a wall (the bed), two layers of water, two of air and the atmosphere, so the free surface is
on the cell face at `z = 0` and the water is 0.2 m deep. The analytic hull is parked 100 m above
the tank (`cg.z = 100`), so `sk0_sdf_hull` marks every cell as open: `phi` is about 100, `chi` is
0 and the three `open` values are 1.

The grid values are `@data:grid`. `@data:` arrays live in `seakeeping.guide.data.json` beside this
guide in laminate-physics and are not shipped with the plugin, so build your own: 17 values per
cell in the order of the cell table, cell `(ix, iy, iz)` at index `(ix * 2 + iy) * 6 + iz`, with
`x = 0.05 + 0.1 * ix`, `y = -0.05 + 0.1 * iy`, `z = -0.25 + 0.1 * iz`; `bc = -1.25` for `iz = 0`,
`-2` for `iz = 5` and 0 otherwise; `alpha = 1` for `iz = 1` and `iz = 2` and 0 otherwise;
`nuT = 1e-5` where `bc = 0`; all other values 0.

First check, still water stays still. Water at rest under gravity is an exact solution, so after
one step every velocity must still be 0. The water volume is 16 cells of 0.001 m^3, 0.016 m^3,
and with no hull the force is 0.

Second check, mass conservation. Setting `alpha = 1` in the two cells `(0, 0, 3)` and `(0, 1, 3)`
raises the water by one cell over the slab `ix = 0`, which adds 0.002 m^3. After one step the
volume must still be 0.018 m^3. The raised water starts to fall, and it cannot fall faster than
free fall, `9.81 * 0.005 = 0.049` m/s, so the largest water speed and the downward velocity of
cell `(0, 0, 3)` lie between 0.01 and 0.049 m/s. The water below is pushed sideways and leaves
the slab in both directions: toward `+x` into `ix = 1`, and toward `-x` into `ix = 3`, which is
the neighbour of `ix = 0` because the grid wraps. The kinetic energy is positive and below that of
all 18 kg of water moving at 0.049 m/s, 0.02 J.

The example covers the main step with no hull, no waves and no stream. It does not check forces on
a craft, the wave maker or beaches, the brick kernels, or a moving craft. Those need grids too
large to write out here; the Pitfalls list what was measured for them. It does not run the
stretched kernels either. In a check for this guide they gave the same kinetic energy and
velocities as the uniform `sk2_mom_sa_predict` step on this tank when every width was 0.1 m, and
with water layers 0.05 m and 0.15 m thick still water stayed still and the raised slab kept its
volume to 0.01 %. The `sea` value is long
because all 32 components must be present.

```json lamp-example
[
  {"note": "Tank grid: 4 x 2 x 6 cells of 0.1 m, 17 floats each.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 816},
   "save": {"grid": "id"}},

  {"note": "@data:grid is 816 values, 17 per cell in the order of the cell table, cell (ix, iy, iz) at index (ix * 2 + iy) * 6 + iz. x = 0.05 + 0.1 * ix, y = -0.05 + 0.1 * iy, z = -0.25 + 0.1 * iz. bc = -1.25 for iz = 0, -2 for iz = 5, else 0. alpha = 1 for iz = 1 and 2, else 0. nuT = 1e-5 where bc = 0. Every other value is 0.",
   "tool": "write_buffer", "arguments": {"id": "$grid", "values": "@data:grid"}},

  {"note": "Turbulence state for sk2_mom_sst_predict: 2 floats per cell, zeros.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 96},
   "save": {"kw": "id"}},

  {"note": "Multigrid shape buffers for levels (2,1,3), (1,1,2), (1,1,1), (1,1,1).",
   "tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 6},
   "save": {"s1": "id"}},

  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 2},
   "save": {"s2": "id"}},

  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1},
   "save": {"s3": "id"}},

  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1},
   "save": {"s4": "id"}},

  {"note": "Stamp the hull. It is parked 100 m above the tank (cg.z = 100), so every cell is open water or air.",
   "tool": "run_kernel", "arguments": {
     "bundle": "seakeeping", "kernel": "sk0_sdf_hull", "out": {"out": "$grid"},
     "inputs": {"grid": "$grid", "dims": [4, [2, 6]],
       "cfg": [[[{"re": 0.005, "im": 0.1}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.42}]],
                [[[0, {"re": 0, "im": 0}], {"re": 0, "im": 0}], 0.2]],
               [[[{"re": 3, "im": 0.6}, {"re": 0.1875, "im": 0.16}], {"re": 0, "im": 0.085}],
                [[{"x": 0, "y": 0, "z": 100}, [{"re": 1, "im": 0}, {"re": 0, "im": 0}]],
                 [{"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}]]]]}},
   "expect": {"faultBits": 0, "outputBufs.out.length": 816}},

  {"note": "Cell (ix 1, iy 0, iz 2) is cell 14, values 238..254: phi is about 100 m, chi is 0, all three faces are open.",
   "tool": "read_buffer", "arguments": {"id": "$grid", "element_offset": 238, "count": 17},
   "expect": {"values.0": 1, "values.3": {"min": 99.0, "max": 101.0}, "values.4": 0,
              "values.14": 1, "values.15": 1, "values.16": 1}},

  {"note": "Time step 1 on still water. The pose is fixed, so sk0 is not repeated.",
   "tool": "run_batch", "arguments": {"calls": [
    {"bundle": "seakeeping", "kernel": "sk2_mom_sst_predict", "out": {"out_0": "$grid", "out_1": "$kw"},
     "inputs": {"grid": "$grid", "kw": "$kw", "dims": [4, [2, 6]],
       "cfg": [[[{"re": 0.005, "im": 0.1}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.42}]],
                [[[0, {"re": 0, "im": 0}], {"re": 0, "im": 0}], 0.2]],
               [[[{"re": 3, "im": 0.6}, {"re": 0.1875, "im": 0.16}], {"re": 0, "im": 0.085}],
                [[{"x": 0, "y": 0, "z": 100}, [{"re": 1, "im": 0}, {"re": 0, "im": 0}]],
                 [{"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}]]]],
       "sea": [0, [[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}]]]}},
    {"bundle": "seakeeping", "kernel": "sk3_prgh_rhs_init", "out": {"out": "$grid"},
     "inputs": {"grid": "$grid", "dims": [4, [2, 6]],
       "cfg": [[[{"re": 0.005, "im": 0.1}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.42}]],
                [[[0, {"re": 0, "im": 0}], {"re": 0, "im": 0}], 0.2]],
               [[[{"re": 3, "im": 0.6}, {"re": 0.1875, "im": 0.16}], {"re": 0, "im": 0.085}],
                [[{"x": 0, "y": 0, "z": 100}, [{"re": 1, "im": 0}, {"re": 0, "im": 0}]],
                 [{"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}]]]],
       "sea": [0, [[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}]]]}},
    {"bundle": "seakeeping", "kernel": "sk4_prgh_mg", "out": {"out": "$grid"},
     "inputs": {"grid": "$grid", "dims": [4, [2, 6]],
       "s1": "$s1", "s2": "$s2", "s3": "$s3", "s4": "$s4",
       "cfg": [[[{"re": 0.005, "im": 0.1}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.42}]],
                [[[0, {"re": 0, "im": 0}], {"re": 0, "im": 0}], 0.2]],
               [[[{"re": 3, "im": 0.6}, {"re": 0.1875, "im": 0.16}], {"re": 0, "im": 0.085}],
                [[{"x": 0, "y": 0, "z": 100}, [{"re": 1, "im": 0}, {"re": 0, "im": 0}]],
                 [{"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}]]]],
       "sea": [0, [[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}]]]}},
    {"bundle": "seakeeping", "kernel": "sk5_vof_vel_step", "out": {"out": "$grid"},
     "inputs": {"grid": "$grid", "dims": [4, [2, 6]],
       "cfg": [[[{"re": 0.005, "im": 0.1}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.42}]],
                [[[0, {"re": 0, "im": 0}], {"re": 0, "im": 0}], 0.2]],
               [[[{"re": 3, "im": 0.6}, {"re": 0.1875, "im": 0.16}], {"re": 0, "im": 0.085}],
                [[{"x": 0, "y": 0, "z": 100}, [{"re": 1, "im": 0}, {"re": 0, "im": 0}]],
                 [{"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}]]]],
       "sea": [0, [[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}]]]}}]},
   "expect": {"faultBits": 0, "count": 4}},

  {"note": "Still water stayed still: Courant number, water speed and air speed are all zero.",
   "tool": "run_kernel", "arguments": {
     "bundle": "seakeeping", "kernel": "sk6_cfl_diag",
     "inputs": {"grid": "$grid", "dims": [4, [2, 6]],
       "cfg": [[[{"re": 0.005, "im": 0.1}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.42}]],
                [[[0, {"re": 0, "im": 0}], {"re": 0, "im": 0}], 0.2]],
               [[[{"re": 3, "im": 0.6}, {"re": 0.1875, "im": 0.16}], {"re": 0, "im": 0.085}],
                [[{"x": 0, "y": 0, "z": 100}, [{"re": 1, "im": 0}, {"re": 0, "im": 0}]],
                 [{"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}]]]]}},
   "expect": {"outputs.out._1.re": {"approx": 0.0, "abs": 1e-9},
              "outputs.out._1.im": {"approx": 0.0, "abs": 1e-9},
              "outputs.out._2._1.re": {"approx": 0.0, "abs": 1e-9}}},

  {"note": "16 water cells of 0.001 m^3; no kinetic energy; no hull, so no force.",
   "tool": "run_kernel", "arguments": {
     "bundle": "seakeeping", "kernel": "sk6_forces_moments",
     "inputs": {"grid": "$grid", "dims": [4, [2, 6]],
       "cfg": [[[{"re": 0.005, "im": 0.1}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.42}]],
                [[[0, {"re": 0, "im": 0}], {"re": 0, "im": 0}], 0.2]],
               [[[{"re": 3, "im": 0.6}, {"re": 0.1875, "im": 0.16}], {"re": 0, "im": 0.085}],
                [[{"x": 0, "y": 0, "z": 100}, [{"re": 1, "im": 0}, {"re": 0, "im": 0}]],
                 [{"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}]]]]}},
   "expect": {"outputs.out._1.re": {"approx": 0.016, "rel": 1e-5},
              "outputs.out._1.im": {"approx": 0.0, "abs": 1e-9},
              "outputs.out._2._1.z": {"approx": 0.0, "abs": 1e-9}}},

  {"note": "Raise the water by one cell in the slab ix = 0: alpha of cells 3 and 9 (iz = 3).",
   "tool": "write_buffer", "arguments": {"id": "$grid", "element_offset": 51, "values": [1]}},

  {"tool": "write_buffer", "arguments": {"id": "$grid", "element_offset": 153, "values": [1]}},

  {"note": "Time step 2: the raised slab starts to collapse.",
   "tool": "run_batch", "arguments": {"calls": [
    {"bundle": "seakeeping", "kernel": "sk2_mom_sst_predict", "out": {"out_0": "$grid", "out_1": "$kw"},
     "inputs": {"grid": "$grid", "kw": "$kw", "dims": [4, [2, 6]],
       "cfg": [[[{"re": 0.005, "im": 0.1}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.42}]],
                [[[0, {"re": 0, "im": 0}], {"re": 0, "im": 0}], 0.2]],
               [[[{"re": 3, "im": 0.6}, {"re": 0.1875, "im": 0.16}], {"re": 0, "im": 0.085}],
                [[{"x": 0, "y": 0, "z": 100}, [{"re": 1, "im": 0}, {"re": 0, "im": 0}]],
                 [{"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}]]]],
       "sea": [0, [[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}]]]}},
    {"bundle": "seakeeping", "kernel": "sk3_prgh_rhs_init", "out": {"out": "$grid"},
     "inputs": {"grid": "$grid", "dims": [4, [2, 6]],
       "cfg": [[[{"re": 0.005, "im": 0.1}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.42}]],
                [[[0, {"re": 0, "im": 0}], {"re": 0, "im": 0}], 0.2]],
               [[[{"re": 3, "im": 0.6}, {"re": 0.1875, "im": 0.16}], {"re": 0, "im": 0.085}],
                [[{"x": 0, "y": 0, "z": 100}, [{"re": 1, "im": 0}, {"re": 0, "im": 0}]],
                 [{"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}]]]],
       "sea": [0, [[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}]]]}},
    {"bundle": "seakeeping", "kernel": "sk4_prgh_mg", "out": {"out": "$grid"},
     "inputs": {"grid": "$grid", "dims": [4, [2, 6]],
       "s1": "$s1", "s2": "$s2", "s3": "$s3", "s4": "$s4",
       "cfg": [[[{"re": 0.005, "im": 0.1}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.42}]],
                [[[0, {"re": 0, "im": 0}], {"re": 0, "im": 0}], 0.2]],
               [[[{"re": 3, "im": 0.6}, {"re": 0.1875, "im": 0.16}], {"re": 0, "im": 0.085}],
                [[{"x": 0, "y": 0, "z": 100}, [{"re": 1, "im": 0}, {"re": 0, "im": 0}]],
                 [{"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}]]]],
       "sea": [0, [[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}]]]}},
    {"bundle": "seakeeping", "kernel": "sk5_vof_vel_step", "out": {"out": "$grid"},
     "inputs": {"grid": "$grid", "dims": [4, [2, 6]],
       "cfg": [[[{"re": 0.005, "im": 0.1}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.42}]],
                [[[0, {"re": 0, "im": 0}], {"re": 0, "im": 0}], 0.2]],
               [[[{"re": 3, "im": 0.6}, {"re": 0.1875, "im": 0.16}], {"re": 0, "im": 0.085}],
                [[{"x": 0, "y": 0, "z": 100}, [{"re": 1, "im": 0}, {"re": 0, "im": 0}]],
                 [{"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}]]]],
       "sea": [0, [[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}]]]}}]},
   "expect": {"faultBits": 0, "count": 4}},

  {"note": "18 water cells: the volume is unchanged, and the water now has kinetic energy.",
   "tool": "run_kernel", "arguments": {
     "bundle": "seakeeping", "kernel": "sk6_forces_moments",
     "inputs": {"grid": "$grid", "dims": [4, [2, 6]],
       "cfg": [[[{"re": 0.005, "im": 0.1}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.42}]],
                [[[0, {"re": 0, "im": 0}], {"re": 0, "im": 0}], 0.2]],
               [[[{"re": 3, "im": 0.6}, {"re": 0.1875, "im": 0.16}], {"re": 0, "im": 0.085}],
                [[{"x": 0, "y": 0, "z": 100}, [{"re": 1, "im": 0}, {"re": 0, "im": 0}]],
                 [{"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}]]]]}},
   "expect": {"outputs.out._1.re": {"approx": 0.018, "rel": 1e-3},
              "outputs.out._1.im": {"min": 1e-4, "max": 0.02}}},

  {"note": "The largest water speed is below free fall, g * dt = 0.049 m/s; neither clip counter fired.",
   "tool": "run_kernel", "arguments": {
     "bundle": "seakeeping", "kernel": "sk6_cfl_diag",
     "inputs": {"grid": "$grid", "dims": [4, [2, 6]],
       "cfg": [[[{"re": 0.005, "im": 0.1}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.42}]],
                [[[0, {"re": 0, "im": 0}], {"re": 0, "im": 0}], 0.2]],
               [[[{"re": 3, "im": 0.6}, {"re": 0.1875, "im": 0.16}], {"re": 0, "im": 0.085}],
                [[{"x": 0, "y": 0, "z": 100}, [{"re": 1, "im": 0}, {"re": 0, "im": 0}]],
                 [{"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}]]]]}},
   "expect": {"outputs.out._1.im": {"min": 0.01, "max": 0.049},
              "outputs.out._2._1.im": 0, "outputs.out._2._2.re": 0}},

  {"note": "w of cell (0, 0, 3), the raised water: it falls, slower than free fall (g * dt = 0.049 m/s).",
   "tool": "read_buffer", "arguments": {"id": "$grid", "element_offset": 61, "count": 1},
   "expect": {"values.0": {"min": -0.049, "max": -0.01}}},

  {"note": "u of cell (1, 0, 2), the +x neighbour of the slab: water leaves toward +x.",
   "tool": "read_buffer", "arguments": {"id": "$grid", "element_offset": 246, "count": 1},
   "expect": {"values.0": {"min": 0.001, "max": 0.02}}},

  {"note": "u of cell (3, 0, 2), the -x neighbour through the periodic wrap: water leaves toward -x.",
   "tool": "read_buffer", "arguments": {"id": "$grid", "element_offset": 654, "count": 1},
   "expect": {"values.0": {"min": -0.02, "max": -0.001}}}
]
```

## Viewing results

`open_view_field` reads a buffer as one number per cell, so it cannot show the 17-value `grid`
buffer directly (the picture is noise). No shipped kernel extracts a field. Compile this helper
once with `compile_lay(bundle='skview', source=...)`; it was compiled and run in Lam Studio:

```
package guide.skview

kernel def sk_field[N17, N](grid: Buf[F32, N17], shape: Buf[I32, N], comp: I32): Buf[F32, N] = {
  View.map(0 until N, shape) { (i, s) => grid(i * 17 + comp) }.toBuf
}

kernel def sk_eta[N17, NXY](
  grid: Buf[F32, N17], shape: Buf[I32, NXY], nz: I32, zBed: F32, dx: F32,
): Buf[F32, NXY] = {
  val zero: F32 = 0.0
  View.map(0 until NXY, shape) { (col, s) =>
    val wet = (0 until 64).foldLeft(zero) { (acc, j) =>
      val jc = if (j < nz) { j } else { nz - 1 }
      val k = (col * nz + jc) * 17
      if (j < nz && grid(k + 2) > -1.125) { acc + grid(k) } else { acc }
    }
    zBed + dx * wet
  }.toBuf
}
```

- One field: `run_kernel(bundle='skview', kernel='sk_field', inputs={grid, shape, comp})` with
  `shape` a zero `i32` buffer of length `N` and `comp` the field number from the cell table
  (0 `alpha`, 4 `chi`, 8 `u`, 11 `pRgh`). Then
  `open_view_field(buffer=<out>, dims=[nx, ny, nz], layout='xyz', mode='slice2d', axis='y')`
  shows a vertical cut with `x` across and `z` up. For `alpha` use `colormap='ocean', min=0,
  max=1`; for velocities and `pRgh` use `colormap='coolwarm'` with symmetric `min` and `max`.
- Free surface: `sk_eta` with `shape` a zero `i32` buffer of length `nx * ny`, `zBed` the `z` of
  the bed surface and `nz <= 64` returns the water height (m) of each column at index
  `ix * ny + iy`. Show it with
  `open_view_field(buffer=<out>, dims=[nx, ny], layout='xyz', mode='heightfield3d')`. This is also
  the layout of `waveEta` in `sdf_raymarch`, with `originX`, `originY` the centre of cell
  `(0, 0)` and spacing `dx`. Under the craft the value is not a surface height.
- A few cells: `read_buffer(id=<grid>, element_offset=17 * cell + field, count=...)`.
- Histories: collect `F`, `M` and `waterVol` from `sk6_forces_moments` and plot them with
  `open_view_plot`, or stream them with `append_plot_points`.
- The craft: `sdf_raymarch` renders the same brick. Its pose with `pivot = 0` and the same `cg`
  and quaternion places the brick as `sk0_sdf_two_level_hull` does.

## Pitfalls

- **The grid wraps around.** Without wall, atmosphere or sponge cells, water that leaves one side
  comes back on the other. In the worked example the slab at `ix = 0` drains into `ix = 3`.
- **Run an `sk0_*` kernel before the first step.** With `open` still 0 every face is closed:
  nothing moves and `faultBits` stays 0.
- **Check `faultBits` after `sk4_prgh_mg`.** With `s1..s4` of the wrong lengths the call returns
  `faultBits = 8` and a wrong pressure; in a check the water volume drifted by 1% in 5 steps.
- **Clip counters mean the run is wrong.** When `velClipHits` or `vofClipHits` is not 0, reduce
  `dt`. In a check with `uInf * dt / dx = 3` both counters fired and the water volume grew by 9%
  in 200 steps.
- **`phase` must advance.** With a constant `phase` the wave maker holds a frozen wave. The same
  holds for every `sea` component.
- **Waves lose height on the way.** In an empty channel (`dx = 0.05` m, wave length 2 m,
  amplitude 0.04 m) the wave reached the middle of the tank with 80% of the requested amplitude
  after 6 s, as a regular wave and as a single `sea` component alike. Measure the incident wave
  ahead of the craft instead of trusting `waveAmp`. The repository's results show that waves about
  10 cells long are damped strongly, and that responses are poor when the wave is shorter than
  the hull.
- **Grid buoyancy is not exactly `rho * g * V`.** The Wigley hull of the validation runs (draft
  3.75 cells) gives 1500.7 N where the exact value is 1471.5 N, and a 1 x 0.5 x 0.5 m box brick
  floating half submerged on `dx = 0.0625` m gives 1218.9 N against 1226.3 N. When integrating
  motion, the reference drivers subtract the calm-water force at the starting pose instead of
  the weight, so the craft starts in equilibrium.
- **Tank size changes the answer.** In the repository's results the calm-water drag of the Wigley
  hull is 1.14 times the experiment in an 8 x 4.8 x 1.8 m tank and 1.66 times in the shallow
  6.4 x 3.2 x 1.0 m basin, and a 1.6 m wide channel with wrap-around sides overshot the motions
  in head waves because of a standing wave across the tank. Use sponge zones on all four sides
  for motion in waves.
- **Element types are not checked.** `grid` and `kw` must be `f32`, `slots` and `s1..s4` `i32`,
  and the brick `pool` and `coarse` `f32`. A buffer of another type is read as raw bytes without
  an error.
- **Stretched and uniform grids do not mix.** A 17-value grid passed to a `*_stretched_*` kernel,
  or a 20-value grid to any other kernel, is read with the wrong stride and no error.
  `sk6_cfl_diag` and the `sk_field` helper above read 17 values per cell; for a stretched grid
  work out the Courant number from the velocities and each cell's own widths, and change 17 to 20
  in the helper.
- **Every number must be present.** `sea` needs all 32 components and `cfg` every field; a short
  array or a missing field is rejected ("Expected array of length 32", "Expected numeric value").
- **The moment is about `cg`, and the brick origin sits at `cg`.** If the brick origin is not the
  centre of gravity, shift `fineOrigin` and `coarseOrigin` as described under Conventions; for a
  mirrored half brick keep the reference point on the mirror plane.
- **Cost through MCP.** The solver takes about 2 ms per step on grids of 100,000 to 160,000 cells
  (repository results, M4 Max). Each call also carries `cfg` and `sea` as JSON: in the checks for
  this guide a 12,800-cell channel took about 40 ms per step with 20 steps per `run_batch`.
