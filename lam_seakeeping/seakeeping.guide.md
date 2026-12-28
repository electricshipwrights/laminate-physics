---
title: Two-Phase Seakeeping Wave Tank
category: 2-Phase & Viscous CFD
summary: Water-and-air viscous flow around a rigid craft in a wave tank on a uniform or stretched grid, with a wave maker, beaches, forward speed, and chunked 6-DOF motion traces.
---

# Two-Phase Seakeeping Wave Tank (`seakeeping`)

`seakeeping` steps an incompressible flow of water and air around a rigid craft in a wave tank.
The craft is an analytic hull or a two-level SDF brick, optionally with up to four foils. The tank
can have a wave maker, absorbing beaches, a uniform stream that stands for forward speed, and
regular or irregular waves. You can either run `sk_evolve_craft_6dof_trace_f32` to step the fluid,
waves, and 6-DOF rigid-body motion together in chunks and collect a 32-column per-step trace
buffer, or chain the single-step kernels (`sk0_*` through `sk6_*`) yourself. The `seakeeping_fsi_grad`
bundle has a related differentiable solver (`@grad`), and the `*_stretched_*` kernels run the
single-step pipeline on a grid whose cell widths vary along each axis.

## Conventions

- **Units and axes.** SI units. `z` is up, gravity is 9.81 m/s^2 toward `-z`, and still water is
  `z = 0`. The grid travels with the craft: water streams toward `+x` at `uInf` (bow toward `-x`).
- **Fluids.** Density `1.2 + 998.8 * alpha` kg/m^3 and viscosity `1.8e-5 + 0.000982 * alpha` Pa s,
  with water fraction `alpha` in `[0, 1]`.
- **Grid.** `N = nx * ny * nz` cubic cells of side `dx`, `dims = [nx, [ny, nz]]`, cell `(ix, iy,
  iz)` at `(ix * ny + iy) * nz + iz` (`iz` fastest). Write lattice cell centres yourself (put a
  cell face on `z = 0`). All neighbour lookups wrap periodically in `x, y, z`; close the tank with
  wall, atmosphere, and sponge `bc` layers.
- **`grid` buffer.** `f32`, length `17 * N`, 17 values per cell:

  | # | Name | Unit | Meaning |
  |---|---|---|---|
  | 0 | `alpha` | - | Water volume fraction, 0 to 1. |
  | 1 | `nuT` | m^2/s | Turbulent viscosity state (start at `1e-5` in fluid cells). |
  | 2 | `bc` | - | Cell type code (below); never modified by kernels. |
  | 3 | `phi` | m | Signed distance to craft (`> 0` in fluid), written by `sk0_*`. |
  | 4 | `chi` | - | Solid fraction (`1` inside `-epsSdf`, `0` outside `+epsSdf`), written by `sk0_*`. |
  | 5-7 | `x, y, z` | m | Cell centre; never modified. |
  | 8-10 | `u, v, w` | m/s | Velocity. |
  | 11 | `pRgh` | Pa | Dynamic pressure (`p = pRgh - rho * 9.81 * z`, `0` in still water). |
  | 12 | `pPrev` | Pa | Previous `pRgh` (start equal to `pRgh`). |
  | 13 | `rhs` | - | Pressure RHS scratch (start at `0`). |
  | 14-16 | `openX, openY, openZ` | - | Open fractions `[0, 1]` of `+x, +y, +z` faces, written by `sk0_*`. |

- **Stretched grid (`*_stretched_*` kernels).** `f32`, length `20 * N`: the 17 values above plus
  cell widths `dx, dy, dz` (m) in 17-19 (`dx` varies only with `ix`, `dy` with `iy`, `dz` with `iz`,
  adjacent ratio `<= 1.15`, face on `z = 0`). Pass the finest width as `dx` in `cfg`; each cell's
  `chi` band scales by `min(dx, dy, dz) / cfg.dx`.
- **`bc` codes.** `0` interior fluid; `0 < bc <= 1` wave-maker blend weight toward incident wave +
  `uInf`; `-1 <= bc < 0` beach blend weight `-bc` toward calm water at `(uInf, 0, 0)`; `-1.25`
  (`-1.75..-1.125`) no-flow wall; `-2` (`< -1.75`) open atmosphere (`pRgh = 0`). Reference tanks put
  bed wall at `iz = 0`, atmosphere at `iz = nz - 1`, air gap below atmosphere, and quadratic sponge
  ramps on open lateral boundaries (16 cells in `x`, 12 in `y` for 4-wall basins).
- **`cfg`.** Nested 31-number tuple passed to every kernel:

  ```
  [[[{"re": dt, "im": dx}, [{"re": uInf, "im": cAlpha}, {"re": omegaJ, "im": betaHb}]],
    [[[waveAmp, {"re": kx, "im": ky}], {"re": omega0, "im": phase}], waterDepth]],
   [[[{"re": L, "im": B}, {"re": T, "im": F}], {"re": chine, "im": epsSdf}],
    [[cg, [{"re": qw, "im": qx}, {"re": qy, "im": qz}]], [vCg, omega]]]]
  ```

  `cg`, `vCg`, `omega` are `{"x": .., "y": .., "z": ..}`. `cAlpha = 1` sharpens `sk5_vof_vel_step`;
  `omegaJ = 0.78, betaHb = 0.42` set sponge pressure damping `(1 + betaHb) * omegaJ`. Regular
  Stokes wave (`waveAmp = 0` disables) uses `omega0^2 = 9.81 * k * tanh(k * waterDepth)` with
  `waterDepth` from bed to `z = 0`. `L, B, T, F, chine` parameterize `sk0_sdf_hull` only;
  `epsSdf` is `0.85 * dx`. `(qw, qx, qy, qz)` rotates craft axes to tank axes; surface velocity is
  `vCg + omega x (r - cg)`.
- **Time-dependent waves.** Single-step kernels (`sk2_*..sk5_*`) take instantaneous `phase =
  (omega0 + kx * uInf) * t + phase0`. `sk_evolve_craft_6dof_trace_f32` advances phases internally
  from `t = 0` offsets in `cfgBase` and `seaBase`: at step `s = stepStart + k` (`t = tOrigin + s *
  dt`) it wraps `(omega0 + kx * uInf) * t + phase0` into `[0, 2*pi)` and multiplies amplitudes by
  `0.5 * (1 - cos(pi * t / tRamp))` while `0 < t < tRamp`.
- **`sea`.** `[enable, [c0, .., c31]]` with 32 linear components `[[amp, {"re": kx, "im": ky}],
  {"re": omega0, "im": phase}]`, active when `enable > 0.5`.
- **Craft geometry.** Craft point `p` maps to `cg + R(q) p` (origin at `cg`).
  - `sk0_sdf_hull`: half-breadth `(B/2) * (1 - (2x/L)^2) * f(z)` on `|x| <= L/2, -T <= z <= F`,
    `f = 1` for `z >= 0` and `(1 - chine)*(1 - s^2) + chine*(1 - s)` for `s = -z/T` (`chine = 0`
    is Wigley).
  - `sk0_sdf_two_level_hull`, `sk0_sdf_two_level_craft`: two-level brick (`pool` `f32`, `slots`
    `i32`, `coarse` `f32`, `brickDims`, `brickGeom`; shift `fineOrigin`/`coarseOrigin` by `-c` to
    place reference point `c` at `cg`). `demiOff > 0` with `symAxis = 1` mirrors demihulls at
    `y = +-demiOff`. `foils` is 4 `SdfFoil3D` records (`active: false` ignored; see `sdf_raymarch`).
- **Auxiliary buffers & outputs.** `kw` (`f32`, `2 * N`, zero-init; kernels seed free-stream `k,
  omega`). `s1..s4` (`i32`, zero-filled shape carriers of sizes `ceil(nx/2^l)*ceil(ny/2^l)*ceil(nz/2^l)`
  for `l = 1..4`). Pass `"out": {"out": "$grid"}` (or `out_0`/`out_1` on SST kernels) so outputs
  stay flat `f32` buffers.
- **`sk6_forces_moments` & `sk6_cfl_diag`.** `sk6_forces_moments` returns `{"_1": {"re": waterVol,
  "im": kinEnergy}, "_2": {"_1": F, "_2": M}}` (fluid pressure + buoyancy + wall shear on craft in
  tank axes about `cg`, excluding weight). `sk6_cfl_diag` returns `{"_1": {"re": maxCo, "im":
  maxUWater}, "_2": {"_1": {"re": maxUAir, "im": velClipHits}, "_2": {"re": vofClipHits, "im":
  maxFaceCo}}}` (limits `2.5 * dx / dt` and `Co_face <= 2.64`).
- **Chunked 6-DOF (`sk_evolve_craft_6dof_trace_f32`).** Steps uniform-grid fluid, waves, and rigid
  body together, writing `traceIn` (`f32`, `32 * steps` when `opts.traceRowOffset = 0`, or
  `32 * totalSteps` when `opts.traceRowOffset < 0` so row `stepStart + k` is written):
  - `rigid0`: `{"cg", "quat": {"wx": {"re", "im"}, "yz": {"re", "im"}}, "vel", "omega", "accEff",
    "alphaBEff", "limitHits"}` (overrides pose/velocity in `cfgBase`).
  - `rigidCfg`: `{"mass", "inertiaB", "gravity", "gammaRelax", "omegaMoor", "fTare", "mTare",
    "posLim", "cgRef", "dofMask"}` (`dofMask` bits `0..5` = surge..yaw: `4` heave, `20` heave+pitch,
    `28` heave+roll+pitch, `63` all 6; pass `gravity = 9.81, fTare.z = 0` or `gravity = 0, fTare.z =
    Fz_calm`; `gammaRelax = 1` unfiltered; `omegaMoor > 0` soft surge/sway/yaw mooring).
  - `probes`: `{"ix0", "iy0", .., "ix3", "iy3"}` column indices (`< 0` disables -> `0.0`).
  - `opts`: `{"tOrigin", "tRamp", "tFree", "kMunk", "useSst", "usePcg", "traceRowOffset"}` (`tFree =
    0` free from step 0, `< 0` captive; `useSst = 1` SST / `0` SA; `usePcg = 0` MG / `1` PCG).
  - Outputs: `"out": {"out_0": "$grid", "out_1_0": "$kw", "out_1_1_0": "$trace"}` plus summary
    `outputs.out_1_1_1 = {"rigid", "tCur", "stepNext", "limitHits", "wallHits"}`.
  - **32-float trace row** (`32 * row`): `0` `t`, `1..3` `cg`, `4..6` `roll,pitch,yaw` (rad, ZYX),
    `7..9` `vel`, `10..12` `omega`, `13..15` `accEff`, `16..18` `alphaBEff` (body axes), `19..21`
    `F`, `22..24` `M`, `25` `waterVol`, `26` `kinEnergy`, `27..30` `eta0..3`, `31` `limitHit + 2*wallHit`.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `sk_evolve_craft_6dof_trace_f32` | 6-DOF chunked | Runs `steps` coupled fluid + wave + 6-DOF steps (`sk0_sdf_two_level_{hull,craft}` -> `sk2_mom_{sst,sa}_predict` -> `sk3` -> `sk4_prgh_{mg,poisson_pcg}` -> `sk5_vof_vel_step` -> `sk6_forces_moments` + `rigid6Step`) and writes `steps x 32` floats into `traceIn`. Outputs `out_0` (`grid`), `out_1_0` (`kw`), `out_1_1_0` (`trace`), `out_1_1_1` (summary). |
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
| `sk2_stretched_mom_sa_predict` | 2, stretched, optional | `sk2_mom_sa_predict` for the 20-value grid. |
| `sk3_stretched_prgh_rhs_init` | 3, stretched | `sk3_prgh_rhs_init` for the 20-value grid. |
| `sk4_stretched_prgh_mg` | 4, stretched | `sk4_prgh_mg` for the 20-value grid. Extra inputs `s1..s4`. |
| `sk4_stretched_prgh_poisson_pcg` | 4, stretched, optional | `sk4_prgh_poisson_pcg` for the 20-value grid. |
| `sk5_stretched_vof_vel_step` | 5, stretched | `sk5_vof_vel_step` for the 20-value grid. |
| `sk5_stretched_vel_correct` | stretched, optional | `sk5_vel_correct` for the 20-value grid (last stage when starting with `sk1_stretched_plic_advect`). |
| `sk1_stretched_plic_advect` | stretched, optional | Start-of-step consistent geometric MYC-PLIC transport of `alpha` and momentum on the 20-value grid. |
| `sk2_stretched_mom_sst_visc` | stretched, optional | Viscous, wall-friction and k-omega SST update without velocity advection, used after `sk1_stretched_plic_advect`. Inputs `grid`, `kw`, `dims`, `cfg`, `sea`; outputs `out_0`, `out_1`. |
| `sk6_stretched_forces_moments` | diagnostic, stretched | `sk6_forces_moments` for the 20-value grid. |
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

1. Write the grid: positions, `bc`, and the starting state. (`write_buffer` takes at most 64 KB
   per call, 963 cells, so write larger grids in pieces with `element_offset` or load a `.npy`
   file with `load_file`.) The reference drivers start from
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
5. For a moving craft on a uniform grid, prefer `sk_evolve_craft_6dof_trace_f32`: allocate `trace`
   of length `32 * totalSteps`, set `opts.traceRowOffset = -1`, and call the kernel in chunks of
   50 to 250 steps so you can report progress and inspect `sk6_cfl_diag` between chunks. Pass
   `outputs.out_1_1_1.rigid` as `rigid0` and `outputs.out_1_1_1.stepNext` as `stepStart` of the
   next chunk; `N` steps in one call and `N` steps split across chunks give bit-identical results.
   (If you use the analytic hull or a stretched grid, integrate the rigid-body equations in your
   own loop between steps and re-run `sk0_*` with the updated `cfg`.)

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

The `@data:` arrays (`@data:grid`, `@data:coarse_box`) live in `seakeeping.guide.data.json` beside
this guide in laminate-physics and are not shipped with the plugin, so build your own:
- `@data:grid` (816 values): 17 values per cell in cell-table order, cell `(ix, iy, iz)` at index
  `(ix * 2 + iy) * 6 + iz`, `x = 0.05 + 0.1 * ix`, `y = -0.05 + 0.1 * iy`, `z = -0.25 + 0.1 * iz`;
  `bc = -1.25` for `iz = 0`, `-2` for `iz = 5`, else 0; `alpha = 1` for `iz = 1, 2`, else 0;
  `nuT = 1e-5` where `bc = 0`; all other values 0.
- `@data:coarse_box` (125 values): coarse-only box brick (`cnx = cny = cnz = 3`,
  `coarseOrigin = (-0.1, -0.1, -0.1)`, `coarseSpacing = (0.1, 0.1, 0.1)`) with
  `max(|px|, |py|, |pz|) - 0.08` for `px, py, pz` in `[-0.2, -0.1, 0, 0.1, 0.2]`.

First check, manual step and mass conservation. With the analytic hull parked 100 m above the
tank, still water has volume `16 * 0.001 = 0.016` m^3 and zero force. Raising `alpha = 1` in cells
`(0, 0, 3)` and `(0, 1, 3)` adds 0.002 m^3 over `ix = 0`; after one `sk2..sk5` step the volume
stays 0.018 m^3, cell `(0, 0, 3)` falls slower than free fall (`g * dt = 0.049` m/s), and water
spreads into `ix = 1` (`+x`) and `ix = 3` (`-x` via periodic wrap).

Second check, chunked 6-DOF motion and trace output (`sk_evolve_craft_6dof_trace_f32`). Placing
`@data:coarse_box` at `cg = (0.2, 0, 0)` on a fresh still-water tank with `mass = 1` kg,
`gravity = 9.81` m/s^2, and `dofMask = 4` (heave), upward buoyancy `Fz = 17.30` N exceeds weight
`9.81` N. Running two 2-step chunks (`stepStart = 0` then `stepStart = 2` continuing from
`outputs.out_1_1_1.rigid`) writes rows 0..1 then 2..3 into one 128-float trace buffer and reaches
`z = 0.0015565` m (`stepNext = 4`), matching a single 4-step call to 0 ULP.

```json lamp-example
[
  {"note": "Tank grid: 4 x 2 x 6 cells of 0.1 m, 17 floats each.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 816}, "save": {"grid": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$grid", "values": "@data:grid"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 96}, "save": {"kw": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 6}, "save": {"s1": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 2}, "save": {"s2": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1}, "save": {"s3": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1}, "save": {"s4": "id"}},

  {"note": "Stamp the analytic hull parked 100 m above the tank (cg.z = 100), so every cell is open.",
   "tool": "run_kernel", "arguments": {
     "bundle": "seakeeping", "kernel": "sk0_sdf_hull", "out": {"out": "$grid"},
     "inputs": {"grid": "$grid", "dims": [4, [2, 6]],
       "cfg": [[[{"re":0.005,"im":0.1},[{"re":0,"im":1},{"re":0.78,"im":0.42}]],[[[0,{"re":0,"im":0}],{"re":0,"im":0}],0.2]],[[[{"re":3,"im":0.6},{"re":0.1875,"im":0.16}],{"re":0,"im":0.085}],[[{"x":0,"y":0,"z":100},[{"re":1,"im":0},{"re":0,"im":0}]],[{"x":0,"y":0,"z":0},{"x":0,"y":0,"z":0}]]]]}},
   "expect": {"faultBits": 0, "outputBufs.out.length": 816}},

  {"note": "Cell (1, 0, 2) is cell 14, values 238..254: phi ~ 100 m, chi = 0, all three faces open.",
   "tool": "read_buffer", "arguments": {"id": "$grid", "element_offset": 238, "count": 17},
   "expect": {"values.0": 1, "values.3": {"min": 99.0, "max": 101.0}, "values.4": 0,
              "values.14": 1, "values.15": 1, "values.16": 1}},

  {"note": "16 still-water cells of 0.001 m^3; zero kinetic energy and zero hull force.",
   "tool": "run_kernel", "arguments": {"bundle": "seakeeping", "kernel": "sk6_forces_moments",
     "inputs": {"grid": "$grid", "dims": [4, [2, 6]],
       "cfg": [[[{"re":0.005,"im":0.1},[{"re":0,"im":1},{"re":0.78,"im":0.42}]],[[[0,{"re":0,"im":0}],{"re":0,"im":0}],0.2]],[[[{"re":3,"im":0.6},{"re":0.1875,"im":0.16}],{"re":0,"im":0.085}],[[{"x":0,"y":0,"z":100},[{"re":1,"im":0},{"re":0,"im":0}]],[{"x":0,"y":0,"z":0},{"x":0,"y":0,"z":0}]]]]}},
   "expect": {"outputs.out._1.re": {"approx": 0.016, "rel": 1e-5},
              "outputs.out._1.im": {"approx": 0.0, "abs": 1e-9},
              "outputs.out._2._1.z": {"approx": 0.0, "abs": 1e-9}}},

  {"note": "Raise the water by one cell in the slab ix = 0: alpha of cells 3 and 9 (iz = 3).",
   "tool": "write_buffer", "arguments": {"id": "$grid", "element_offset": 51, "values": [1]}},
  {"tool": "write_buffer", "arguments": {"id": "$grid", "element_offset": 153, "values": [1]}},

  {"note": "Manual single-step chain: the raised slab starts to collapse.",
   "tool": "run_batch", "arguments": {"calls": [
    {"bundle": "seakeeping", "kernel": "sk2_mom_sst_predict", "out": {"out_0": "$grid", "out_1": "$kw"},
     "inputs": {"grid": "$grid", "kw": "$kw", "dims": [4, [2, 6]],
       "cfg": [[[{"re":0.005,"im":0.1},[{"re":0,"im":1},{"re":0.78,"im":0.42}]],[[[0,{"re":0,"im":0}],{"re":0,"im":0}],0.2]],[[[{"re":3,"im":0.6},{"re":0.1875,"im":0.16}],{"re":0,"im":0.085}],[[{"x":0,"y":0,"z":100},[{"re":1,"im":0},{"re":0,"im":0}]],[{"x":0,"y":0,"z":0},{"x":0,"y":0,"z":0}]]]],
       "sea": [0, [[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}]]]}},
    {"bundle": "seakeeping", "kernel": "sk3_prgh_rhs_init", "out": {"out": "$grid"},
     "inputs": {"grid": "$grid", "dims": [4, [2, 6]],
       "cfg": [[[{"re":0.005,"im":0.1},[{"re":0,"im":1},{"re":0.78,"im":0.42}]],[[[0,{"re":0,"im":0}],{"re":0,"im":0}],0.2]],[[[{"re":3,"im":0.6},{"re":0.1875,"im":0.16}],{"re":0,"im":0.085}],[[{"x":0,"y":0,"z":100},[{"re":1,"im":0},{"re":0,"im":0}]],[{"x":0,"y":0,"z":0},{"x":0,"y":0,"z":0}]]]],
       "sea": [0, [[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}]]]}},
    {"bundle": "seakeeping", "kernel": "sk4_prgh_mg", "out": {"out": "$grid"},
     "inputs": {"grid": "$grid", "dims": [4, [2, 6]], "s1": "$s1", "s2": "$s2", "s3": "$s3", "s4": "$s4",
       "cfg": [[[{"re":0.005,"im":0.1},[{"re":0,"im":1},{"re":0.78,"im":0.42}]],[[[0,{"re":0,"im":0}],{"re":0,"im":0}],0.2]],[[[{"re":3,"im":0.6},{"re":0.1875,"im":0.16}],{"re":0,"im":0.085}],[[{"x":0,"y":0,"z":100},[{"re":1,"im":0},{"re":0,"im":0}]],[{"x":0,"y":0,"z":0},{"x":0,"y":0,"z":0}]]]],
       "sea": [0, [[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}]]]}},
    {"bundle": "seakeeping", "kernel": "sk5_vof_vel_step", "out": {"out": "$grid"},
     "inputs": {"grid": "$grid", "dims": [4, [2, 6]],
       "cfg": [[[{"re":0.005,"im":0.1},[{"re":0,"im":1},{"re":0.78,"im":0.42}]],[[[0,{"re":0,"im":0}],{"re":0,"im":0}],0.2]],[[[{"re":3,"im":0.6},{"re":0.1875,"im":0.16}],{"re":0,"im":0.085}],[[{"x":0,"y":0,"z":100},[{"re":1,"im":0},{"re":0,"im":0}]],[{"x":0,"y":0,"z":0},{"x":0,"y":0,"z":0}]]]],
       "sea": [0, [[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}]]]}}]},
   "expect": {"faultBits": 0, "count": 4}},

  {"note": "18 water cells: volume conserved at 0.018 m^3, positive kinetic energy.",
   "tool": "run_kernel", "arguments": {"bundle": "seakeeping", "kernel": "sk6_forces_moments",
     "inputs": {"grid": "$grid", "dims": [4, [2, 6]],
       "cfg": [[[{"re":0.005,"im":0.1},[{"re":0,"im":1},{"re":0.78,"im":0.42}]],[[[0,{"re":0,"im":0}],{"re":0,"im":0}],0.2]],[[[{"re":3,"im":0.6},{"re":0.1875,"im":0.16}],{"re":0,"im":0.085}],[[{"x":0,"y":0,"z":100},[{"re":1,"im":0},{"re":0,"im":0}]],[{"x":0,"y":0,"z":0},{"x":0,"y":0,"z":0}]]]]}},
   "expect": {"outputs.out._1.re": {"approx": 0.018, "rel": 1e-3},
              "outputs.out._1.im": {"min": 1e-4, "max": 0.02}}},

  {"note": "Water speed below free fall (0.049 m/s); neither clip counter fired.",
   "tool": "run_kernel", "arguments": {"bundle": "seakeeping", "kernel": "sk6_cfl_diag",
     "inputs": {"grid": "$grid", "dims": [4, [2, 6]],
       "cfg": [[[{"re":0.005,"im":0.1},[{"re":0,"im":1},{"re":0.78,"im":0.42}]],[[[0,{"re":0,"im":0}],{"re":0,"im":0}],0.2]],[[[{"re":3,"im":0.6},{"re":0.1875,"im":0.16}],{"re":0,"im":0.085}],[[{"x":0,"y":0,"z":100},[{"re":1,"im":0},{"re":0,"im":0}]],[{"x":0,"y":0,"z":0},{"x":0,"y":0,"z":0}]]]]}},
   "expect": {"outputs.out._1.im": {"min": 0.01, "max": 0.049},
              "outputs.out._2._1.im": 0, "outputs.out._2._2.re": 0}},

  {"note": "w of cell (0, 0, 3), u of (1, 0, 2), and u of (3, 0, 2) through the periodic wrap.",
   "tool": "read_buffer", "arguments": {"id": "$grid", "element_offset": 61, "count": 1},
   "expect": {"values.0": {"min": -0.049, "max": -0.01}}},
  {"tool": "read_buffer", "arguments": {"id": "$grid", "element_offset": 246, "count": 1},
   "expect": {"values.0": {"min": 0.001, "max": 0.02}}},
  {"tool": "read_buffer", "arguments": {"id": "$grid", "element_offset": 654, "count": 1},
   "expect": {"values.0": {"min": -0.02, "max": -0.001}}},

  {"note": "Chunked 6-DOF check: coarse-only floating box brick (@data:coarse_box) on a fresh still-water tank.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 1}, "save": {"pool": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1}, "save": {"slots": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$slots", "values": [-1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 125}, "save": {"coarse": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$coarse", "values": "@data:coarse_box"}},
  {"tool": "write_buffer", "arguments": {"id": "$grid", "values": "@data:grid"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 96}, "save": {"kwB": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 128}, "save": {"trB": "id"}},

  {"note": "Chunk 1: steps 0..1 (free heave dofMask = 4).",
   "tool": "run_kernel", "arguments": {
     "bundle": "seakeeping", "kernel": "sk_evolve_craft_6dof_trace_f32",
     "out": {"out_0": "$grid", "out_1_0": "$kwB", "out_1_1_0": "$trB"},
     "inputs": {"grid": "$grid", "kw": "$kwB", "traceIn": "$trB",
       "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
       "s1": "$s1", "s2": "$s2", "s3": "$s3", "s4": "$s4", "dims": [4, [2, 6]],
       "brickDims": {"nx":0,"ny":0,"nz":0,"blockSize":0,"bdx":0,"bdy":0,"bdz":0,"cnx":3,"cny":3,"cnz":3,"symAxis":-1},
       "brickGeom": {"fineOrigin":{"x":0,"y":0,"z":0},"fineSpacing":{"x":1,"y":1,"z":1},"coarseOrigin":{"x":-0.1,"y":-0.1,"z":-0.1},"coarseSpacing":{"x":0.1,"y":0.1,"z":0.1},"symValue":0},
       "foils": [
         {"section":{"thickness":0,"xThickness":0,"camber":0,"xCamber":0,"leRadius":0,"teWedge":0,"leCamberAngle":0,"teCamberAngle":0,"teThickness":0,"hasLeRadius":false,"hasTeWedge":false,"hasLeCamberAngle":false,"hasTeCamberAngle":false},"planform":{"spanMin":0,"spanMax":0,"chordRoot":0,"chordTip":0,"sweepTip":0,"dihedralTip":0,"twistRoot":0,"twistTip":0,"dThicknessTip":0,"dCamberTip":0,"tipRadius":0,"capMin":false},"mountOrigin":{"x":0,"y":0,"z":0},"mountQuat":{"wx":{"re":1,"im":0},"yz":{"re":0,"im":0}},"symAxis":-1,"symValue":0,"demiOff":0,"csgOp":0,"smoothK":0,"active":false},
         {"section":{"thickness":0,"xThickness":0,"camber":0,"xCamber":0,"leRadius":0,"teWedge":0,"leCamberAngle":0,"teCamberAngle":0,"teThickness":0,"hasLeRadius":false,"hasTeWedge":false,"hasLeCamberAngle":false,"hasTeCamberAngle":false},"planform":{"spanMin":0,"spanMax":0,"chordRoot":0,"chordTip":0,"sweepTip":0,"dihedralTip":0,"twistRoot":0,"twistTip":0,"dThicknessTip":0,"dCamberTip":0,"tipRadius":0,"capMin":false},"mountOrigin":{"x":0,"y":0,"z":0},"mountQuat":{"wx":{"re":1,"im":0},"yz":{"re":0,"im":0}},"symAxis":-1,"symValue":0,"demiOff":0,"csgOp":0,"smoothK":0,"active":false},
         {"section":{"thickness":0,"xThickness":0,"camber":0,"xCamber":0,"leRadius":0,"teWedge":0,"leCamberAngle":0,"teCamberAngle":0,"teThickness":0,"hasLeRadius":false,"hasTeWedge":false,"hasLeCamberAngle":false,"hasTeCamberAngle":false},"planform":{"spanMin":0,"spanMax":0,"chordRoot":0,"chordTip":0,"sweepTip":0,"dihedralTip":0,"twistRoot":0,"twistTip":0,"dThicknessTip":0,"dCamberTip":0,"tipRadius":0,"capMin":false},"mountOrigin":{"x":0,"y":0,"z":0},"mountQuat":{"wx":{"re":1,"im":0},"yz":{"re":0,"im":0}},"symAxis":-1,"symValue":0,"demiOff":0,"csgOp":0,"smoothK":0,"active":false},
         {"section":{"thickness":0,"xThickness":0,"camber":0,"xCamber":0,"leRadius":0,"teWedge":0,"leCamberAngle":0,"teCamberAngle":0,"teThickness":0,"hasLeRadius":false,"hasTeWedge":false,"hasLeCamberAngle":false,"hasTeCamberAngle":false},"planform":{"spanMin":0,"spanMax":0,"chordRoot":0,"chordTip":0,"sweepTip":0,"dihedralTip":0,"twistRoot":0,"twistTip":0,"dThicknessTip":0,"dCamberTip":0,"tipRadius":0,"capMin":false},"mountOrigin":{"x":0,"y":0,"z":0},"mountQuat":{"wx":{"re":1,"im":0},"yz":{"re":0,"im":0}},"symAxis":-1,"symValue":0,"demiOff":0,"csgOp":0,"smoothK":0,"active":false}
       ],
       "demiOff": 0.0,
       "cfgBase": [[[{"re":0.005,"im":0.1},[{"re":0,"im":1},{"re":0.78,"im":0.42}]],[[[0,{"re":0,"im":0}],{"re":0,"im":0}],0.2]],[[[{"re":3,"im":0.6},{"re":0.1875,"im":0.16}],{"re":0,"im":0.085}],[[{"x":0.2,"y":0,"z":0},[{"re":1,"im":0},{"re":0,"im":0}]],[{"x":0,"y":0,"z":0},{"x":0,"y":0,"z":0}]]]],
       "seaBase": [0, [[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}]]],
       "rigid0": {"cg":{"x":0.2,"y":0,"z":0},"quat":{"wx":{"re":1,"im":0},"yz":{"re":0,"im":0}},"vel":{"x":0,"y":0,"z":0},"omega":{"x":0,"y":0,"z":0},"accEff":{"x":0,"y":0,"z":0},"alphaBEff":{"x":0,"y":0,"z":0},"limitHits":0},
       "rigidCfg": {"mass":1.0,"inertiaB":{"x":0.01,"y":0.01,"z":0.01},"gravity":9.81,"gammaRelax":1.0,"omegaMoor":0.0,"fTare":{"x":0,"y":0,"z":0},"mTare":{"x":0,"y":0,"z":0},"posLim":{"x":0.1,"y":0.1,"z":0.1},"cgRef":{"x":0.2,"y":0,"z":0},"dofMask":4},
       "probes": {"ix0":0,"iy0":0,"ix1":3,"iy1":1,"ix2":-1,"iy2":-1,"ix3":-1,"iy3":-1},
       "opts": {"tOrigin":0.0,"tRamp":0.0,"tFree":0.0,"kMunk":0.0,"useSst":1,"usePcg":0,"traceRowOffset":-1},
       "stepStart": 0, "steps": 2}},
   "save": {"rig2": "outputs.out_1_1_1.rigid", "next2": "outputs.out_1_1_1.stepNext"},
   "expect": {"faultBits": 0, "outputs.out_1_1_1.stepNext": 2,
              "outputs.out_1_1_1.limitHits": 0, "outputs.out_1_1_1.wallHits": 0}},

  {"note": "Chunk 2: steps 2..3 continuing from Chunk 1 rigid state and stepNext.",
   "tool": "run_kernel", "arguments": {
     "bundle": "seakeeping", "kernel": "sk_evolve_craft_6dof_trace_f32",
     "out": {"out_0": "$grid", "out_1_0": "$kwB", "out_1_1_0": "$trB"},
     "inputs": {"grid": "$grid", "kw": "$kwB", "traceIn": "$trB",
       "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
       "s1": "$s1", "s2": "$s2", "s3": "$s3", "s4": "$s4", "dims": [4, [2, 6]],
       "brickDims": {"nx":0,"ny":0,"nz":0,"blockSize":0,"bdx":0,"bdy":0,"bdz":0,"cnx":3,"cny":3,"cnz":3,"symAxis":-1},
       "brickGeom": {"fineOrigin":{"x":0,"y":0,"z":0},"fineSpacing":{"x":1,"y":1,"z":1},"coarseOrigin":{"x":-0.1,"y":-0.1,"z":-0.1},"coarseSpacing":{"x":0.1,"y":0.1,"z":0.1},"symValue":0},
       "foils": [
         {"section":{"thickness":0,"xThickness":0,"camber":0,"xCamber":0,"leRadius":0,"teWedge":0,"leCamberAngle":0,"teCamberAngle":0,"teThickness":0,"hasLeRadius":false,"hasTeWedge":false,"hasLeCamberAngle":false,"hasTeCamberAngle":false},"planform":{"spanMin":0,"spanMax":0,"chordRoot":0,"chordTip":0,"sweepTip":0,"dihedralTip":0,"twistRoot":0,"twistTip":0,"dThicknessTip":0,"dCamberTip":0,"tipRadius":0,"capMin":false},"mountOrigin":{"x":0,"y":0,"z":0},"mountQuat":{"wx":{"re":1,"im":0},"yz":{"re":0,"im":0}},"symAxis":-1,"symValue":0,"demiOff":0,"csgOp":0,"smoothK":0,"active":false},
         {"section":{"thickness":0,"xThickness":0,"camber":0,"xCamber":0,"leRadius":0,"teWedge":0,"leCamberAngle":0,"teCamberAngle":0,"teThickness":0,"hasLeRadius":false,"hasTeWedge":false,"hasLeCamberAngle":false,"hasTeCamberAngle":false},"planform":{"spanMin":0,"spanMax":0,"chordRoot":0,"chordTip":0,"sweepTip":0,"dihedralTip":0,"twistRoot":0,"twistTip":0,"dThicknessTip":0,"dCamberTip":0,"tipRadius":0,"capMin":false},"mountOrigin":{"x":0,"y":0,"z":0},"mountQuat":{"wx":{"re":1,"im":0},"yz":{"re":0,"im":0}},"symAxis":-1,"symValue":0,"demiOff":0,"csgOp":0,"smoothK":0,"active":false},
         {"section":{"thickness":0,"xThickness":0,"camber":0,"xCamber":0,"leRadius":0,"teWedge":0,"leCamberAngle":0,"teCamberAngle":0,"teThickness":0,"hasLeRadius":false,"hasTeWedge":false,"hasLeCamberAngle":false,"hasTeCamberAngle":false},"planform":{"spanMin":0,"spanMax":0,"chordRoot":0,"chordTip":0,"sweepTip":0,"dihedralTip":0,"twistRoot":0,"twistTip":0,"dThicknessTip":0,"dCamberTip":0,"tipRadius":0,"capMin":false},"mountOrigin":{"x":0,"y":0,"z":0},"mountQuat":{"wx":{"re":1,"im":0},"yz":{"re":0,"im":0}},"symAxis":-1,"symValue":0,"demiOff":0,"csgOp":0,"smoothK":0,"active":false},
         {"section":{"thickness":0,"xThickness":0,"camber":0,"xCamber":0,"leRadius":0,"teWedge":0,"leCamberAngle":0,"teCamberAngle":0,"teThickness":0,"hasLeRadius":false,"hasTeWedge":false,"hasLeCamberAngle":false,"hasTeCamberAngle":false},"planform":{"spanMin":0,"spanMax":0,"chordRoot":0,"chordTip":0,"sweepTip":0,"dihedralTip":0,"twistRoot":0,"twistTip":0,"dThicknessTip":0,"dCamberTip":0,"tipRadius":0,"capMin":false},"mountOrigin":{"x":0,"y":0,"z":0},"mountQuat":{"wx":{"re":1,"im":0},"yz":{"re":0,"im":0}},"symAxis":-1,"symValue":0,"demiOff":0,"csgOp":0,"smoothK":0,"active":false}
       ],
       "demiOff": 0.0,
       "cfgBase": [[[{"re":0.005,"im":0.1},[{"re":0,"im":1},{"re":0.78,"im":0.42}]],[[[0,{"re":0,"im":0}],{"re":0,"im":0}],0.2]],[[[{"re":3,"im":0.6},{"re":0.1875,"im":0.16}],{"re":0,"im":0.085}],[[{"x":0.2,"y":0,"z":0},[{"re":1,"im":0},{"re":0,"im":0}]],[{"x":0,"y":0,"z":0},{"x":0,"y":0,"z":0}]]]],
       "seaBase": [0, [[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}],[[0,{"re":0,"im":0}],{"re":0,"im":0}]]],
       "rigid0": "$rig2",
       "rigidCfg": {"mass":1.0,"inertiaB":{"x":0.01,"y":0.01,"z":0.01},"gravity":9.81,"gammaRelax":1.0,"omegaMoor":0.0,"fTare":{"x":0,"y":0,"z":0},"mTare":{"x":0,"y":0,"z":0},"posLim":{"x":0.1,"y":0.1,"z":0.1},"cgRef":{"x":0.2,"y":0,"z":0},"dofMask":4},
       "probes": {"ix0":0,"iy0":0,"ix1":3,"iy1":1,"ix2":-1,"iy2":-1,"ix3":-1,"iy3":-1},
       "opts": {"tOrigin":0.0,"tRamp":0.0,"tFree":0.0,"kMunk":0.0,"useSst":1,"usePcg":0,"traceRowOffset":-1},
       "stepStart": "$next2", "steps": 2}},
   "expect": {"faultBits": 0, "outputs.out_1_1_1.stepNext": 4,
              "outputs.out_1_1_1.rigid.cg.z": {"approx": 0.001556486, "abs": 1e-7}}},

  {"note": "Trace row 0 (written by Chunk 1) and row 3 (written by Chunk 2) in the shared trace buffer.",
   "tool": "read_buffer", "arguments": {"id": "$trB", "element_offset": 0, "count": 32},
   "expect": {"values.0": {"approx": 0.005, "abs": 1e-6},
              "values.3": {"approx": 0.0001873, "rel": 2e-3},
              "values.21": {"approx": 17.3028, "rel": 2e-3},
              "values.25": {"approx": 0.014238, "rel": 2e-3},
              "values.31": 0}},
  {"tool": "read_buffer", "arguments": {"id": "$trB", "element_offset": 96, "count": 32},
   "expect": {"values.0": {"approx": 0.02, "abs": 1e-6},
              "values.3": {"approx": 0.001556486, "abs": 1e-7},
              "values.21": {"approx": 14.4701, "rel": 2e-3},
              "values.27": {"approx": -0.000138, "abs": 1e-5}}}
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
- Histories: `sk_evolve_craft_6dof_trace_f32` writes a `steps x 32` `f32` buffer (`out_1_1_0`)
  that `read_buffer`, `save_buffer(shape=[totalSteps, 32])`, and `open_view_plot` /
  `append_plot_points` read directly. With the single-step kernels, collect `F`, `M` and `waterVol`
  from `sk6_forces_moments`.
- The craft: `sdf_raymarch` renders the same brick. Its pose with `pivot = 0` and the same `cg`
  and quaternion places the brick as `sk0_sdf_two_level_hull` does.

## Pitfalls

- **Periodic wrap.** Without wall, atmosphere, or sponge cells, flow leaving one side re-enters the
  opposite side (in the worked example `ix = 0` drains into `ix = 3`). Use sponge zones on all four
  sides for motion in waves.
- **Run `sk0_*` before manual stepping.** With `open = 0` every face stays closed (`faultBits = 0`,
  zero motion). `sk_evolve_craft_6dof_trace_f32` runs `sk0_sdf_two_level_{hull,craft}` every step.
- **Check `faultBits` and CFL clip counters.** Wrong `s1..s4` lengths return `faultBits = 8` on
  `sk4_prgh_mg`; `velClipHits > 0` or `vofClipHits > 0` in `sk6_cfl_diag` means `dt` is too large.
- **Wave phase & numeric damping.** In single-step kernels `phase` must advance every step. Short
  waves (~10 cells per wavelength) damp along the tank (~20 % over 3 wavelengths at `dx = 0.05` m,
  `lambda = 2` m); sample incident wave probes (`probes` in `sk_evolve_craft_6dof_trace_f32`) ahead
  of the craft rather than trusting `waveAmp`.
- **Calm-water tare.** Discrete cut-cell buoyancy differs from `rho * g * V` by ~0.5–2 % on coarse
  drafts; either pass `gravity = 0` with `fTare.z = Fz_calm` (and `mTare` from calm equilibrium) or
  let heave/trim settle before wave arrival.
- **Buffer dtypes & grid strides are unchecked.** `grid`, `kw`, `traceIn`, `pool`, `coarse` must be
  `f32`; `slots` and `s1..s4` must be `i32`. Never mix 17-value uniform and 20-value stretched grids.
- **Complete JSON inputs.** `sea` requires all 32 components and `foils` all 4 entries. Moments are
  about `cg`, and the brick origin sits at `cg` unless shifted in `brickGeom`.
- **MCP batching.** On 100k–160k cells a GPU step takes ~2 ms (M4 Max); calling
  `sk_evolve_craft_6dof_trace_f32` with `steps = 100..250` avoids per-step JSON overhead while
  keeping live progress and field views responsive between chunks.
