---
title: Two-Phase Free-Surface Flow (VOF Navier-Stokes)
category: 2-Phase & Viscous CFD
summary: Air-water Navier-Stokes on a uniform or stretched 3D grid with a VOF free surface, pressure projection and LES or RANS turbulence, around block-mask tanks or SDF-brick hulls and foils, with force and CFL diagnostics.
---

# Two-Phase Free-Surface Flow (VOF Navier-Stokes) (`interfoam`)

Solves the incompressible air-water Navier-Stokes equations on a Cartesian grid with a
volume-of-fluid (VOF) free surface: dam breaks, sloshing, slamming, and wave and viscous forces on
fixed hulls and foils, with optional cavitation. One time step is a short sequence of kernels, each
taking the whole grid and returning a new one. There are two families with the same stages:
block-mask kernels (`if1`..`if6`), where a solid is a set of whole cells, for axis-aligned tanks
and boxes; and SDF kernels (`if0_sdf_*`, `if2_sdf_*`..`if6_sdf_*`), where a hull or foil is a
smooth surface sampled from an SDF brick, for every curved body. The `*_sdf_stretched_*` kernels
are the SDF stages for a grid whose cell widths vary along each axis, so cells can be small near
the body and large far from it.

The body does not move. For a hull moving in waves use `seakeeping`; for a single-fluid wake with
no free surface use `les`; to test interface advection alone use `vof3d`.

## Conventions

- **Units.** SI throughout: metres, seconds, kilograms, pascals, newtons. Density and viscosity
  are fixed in the kernels: `rho = 1.2 + 998.8*alpha` kg/m^3 and `mu = 1.8e-5 + 0.000982*alpha`
  Pa s (air at `alpha = 0`, water at `alpha = 1`). Gravity is not fixed: it enters only through
  the `gz` value you write into every cell.
- **Grid and cell order.** `dims` is the nested value `[nx, [ny, nz]]`; cells are cubes of side
  `dx`; `z` is up. Cell `(ix, iy, iz)` is at flat index `(ix*ny + iy)*nz + iz`: `z` varies fastest.
  `N = nx*ny*nz`.
- **The grid wraps around** in all three directions. A closed tank needs explicit wall cells, and
  one layer of wall cells closes both ends of its axis (a floor at `iz = 0` is also the lid above
  `iz = nz-1`). A dimension of 1 gives a two-dimensional case.
- **Block-mask cell (`grid` in `if1`..`if6`).** 10 `f32` per cell, in this order:
  `alpha, nuT, gz, bc, u, v, w, p_rgh, p_prev, rhs`. Allocate `alloc_buffer(dtype='f32',
  length=10*N)`.
- **SDF cell (`grid` in every `*_sdf_*` kernel).** 15 `f32` per cell:
  `alpha, nuT, gz, bc, phi, chi, u, v, w, p_rgh, p_prev, rhs, open.x, open.y, open.z`. Allocate
  `alloc_buffer(dtype='f32', length=15*N)`.
- **Stretched cell (`grid` in every `*_sdf_stretched_*` kernel).** 18 `f32` per cell: the 15 SDF
  values, then the cell's own widths `dx, dy, dz` in metres. Allocate `alloc_buffer(dtype='f32',
  length=18*N)`. The grid is rectilinear: `dx` depends only on `ix`, `dy` only on `iy` and `dz`
  only on `iz`. You write the widths and the kernels never change them. Compute `gz` at each
  cell's own centre and put the still-water level on a cell face. Here `dx` in `cfg` is a reference
  width (pass the finest cell width). Velocity is cut to `2.5/dt` times the cell width along each
  axis, and eddy viscosity to `0.08/dt` times the smallest width squared.
- **Cell fields.**
  - `alpha`: water volume fraction, 1 = water, 0 = air. Use 0 in wall cells.
  - `nuT`: eddy viscosity in m^2/s. The LES and SST predictors overwrite it, so start it at 0.
    The SA predictors carry it from step to step; the validation scripts start it at `1e-5`
    (block-mask) or `1e-4` (SDF) in fluid cells.
  - `gz`: `g * (z - z_ref)` at the cell centre, in m^2/s^2, with `g = 9.81` and `z` up. It is
    negative below `z_ref`. See "Hydrostatic start" for the choice of `z_ref`.
  - `bc`: the cell type, see below.
  - `u, v, w`: velocity at the cell centre, m/s.
  - `p_rgh`: pressure with the hydrostatic part removed, in Pa. Total pressure is
    `p = p_rgh - rho*gz`. `p_prev` and `rhs` are scratch for the pressure solve; start them at 0.
  - `phi`, `chi`, `open` (SDF only) are written by `if0_sdf_two_level_geom`: `phi` is the signed
    distance to the body in metres (positive in the fluid, zero or negative inside the body), `chi`
    is the smooth solid fraction from 0 to 1, and `open.x/y/z` are the open fractions of the cell's
    `+x`, `+y` and `+z` faces. Before that kernel runs, fill them with `10, 0, 1, 1, 1`.
- **`bc` values.**
  - `0`: fluid.
  - `0 < bc <= 1`: sponge of that strength. Each step the velocity moves the fraction `bc` of the
    way to `(uInf, 0, 0)`, `alpha` moves toward still water (1 where `gz < 0`, else 0), and `p_rgh`
    is multiplied by `1 - bc`. The validation tanks ramp `bc` quadratically from 0 to 0.65 over the
    6 cells nearest the inlet and the 10 nearest the outlet.
  - `-1`: solid wall (tank side, floor, lid). No flow through it; friction on it follows a
    smooth-wall law of the wall.
  - `-1.25`: solid body cell, block-mask grids only. It behaves like `-1`, and in addition
    `if6_two_phase_forces` adds up the force on these cells.
  - `-2`: open atmosphere. `p_rgh` is held at 0, air passes freely (the cell copies the velocity
    of the cell below it) and water does not cross. Use it for the top layer of an open tank.
  - The kernels test ranges: solid is `bc <= -0.5`, body is `-1.75 <= bc < -1.125`, atmosphere is
    `bc < -1.75`.
- **Hydrostatic start.** With `z_ref` at the still-water level, `p_rgh = 0` everywhere is exact
  hydrostatic balance: still water then stays exactly still. Sponge cells require this choice,
  because they use the sign of `gz` to decide where water belongs. Without sponge cells any
  `z_ref` works, but then `p_rgh = 0` is not in balance; the same holds for a start that is not at
  rest (a dam break). In those cases run `if3_prgh_rhs_init` then `if4_prgh_poisson_pcg` once
  before the first step, so the pressure matches the starting `alpha`.
- **`cfg`** is `[{"re": dt, "im": dx}, [{"re": uInf, "im": cAlpha}, {"re": omegaJ, "im": betaHb}]]`.
  - `dt` is the time step in seconds and `dx` the cell size in metres.
  - `uInf` is the free-stream speed along `+x`, in m/s. Sponge cells relax toward it, and in the
    SDF kernels the tank walls are taken to move at it, so a body held fixed in a stream is the
    towing-tank case. Use 0 for a tank at rest. For a stream, also start every fluid and
    atmosphere cell with `u = uInf`.
  - `cAlpha` sharpens the interface in the CICSAM-based VOF kernels (`if5_vof_vel_step`,
    `if5_sdf_vof_vel_step` and the legacy `if1a`/`if1b`): it is used clamped to 0..1, where 1 is
    full compression and 0 is plain van Leer limiting. Use 1. The PLIC kernels ignore it.
  - `omegaJ`, `betaHb` are the relaxation and momentum factors of the legacy Jacobi pressure
    sweep. The multigrid and PCG kernels use them only for the pressure damping in sponge cells.
    Keep `0.78` and `0.58`.
- **Multigrid scratch (`s1`..`s4`)** for `if4_prgh_mg`, `if4_sdf_prgh_mg`, `if4_sdf_prgh_mg_cav`
  and `if4_sdf_stretched_prgh_mg`: four `i32` buffers whose lengths give the cell counts of the four coarser
  grid levels. Their contents are never read. Each level halves every dimension, rounding up. For
  `80 x 32 x 40` the lengths are `40*16*20 = 12800`, `20*8*10 = 1600`, `10*4*5 = 200` and
  `5*2*3 = 30`.
- **`kw` buffer** for the SST predictors: 2 `f32` per cell, turbulent kinetic energy `k` (m^2/s^2)
  and specific dissipation `omega` (1/s). Allocate `f32` of length `2*N` and leave it zero: zero
  entries are replaced by a free-stream value on first use. These kernels return two buffers,
  `out_0` (the grid) and `out_1` (`kw`); pass both back in on the next step.
- **Diagnostics** come back as `{"_1": {re, im}, "_2": {"_1": {re, im}, "_2": {re, im}}}` (6-value
  `IfDiag6`) or `{"_1": {re, im}, "_2": {"_1": {x, y, z}, "_2": {x, y, z}}}` (8-value `IfWrench8`).
  - `if6_two_phase_forces`, `if6_sdf_two_phase_forces`, `if6_sdf_stretched_two_phase_forces`:
    `_1.re` water volume (m^3), `_1.im` kinetic energy of air and water (J), `_2._1.re` and `_2._1.im` total `x` and `z` momentum
    (kg m/s), `_2._2.re` and `_2._2.im` the force of the fluid on the body along `x` and `z` (N).
    The force includes buoyancy.
  - `if6_sdf_forces_moments`, `if6_sdf_stretched_forces_moments`:
    `_1.re` water volume (m^3), `_1.im` kinetic energy (J), `_2._1` (`{x, y, z}`) 3D pressure +
    wall-shear force on the body (N, including buoyancy), and `_2._2` (`{x, y, z}`) 3D moment
    `(r - xRef) x dF` about `xRef` (N m). `if6_sdf_forces_moments` adds `gridOrigin`, `xRef`;
    `if6_sdf_stretched_forces_moments` adds `pos` (`3*N` `f32` cell centres, before `dims`), `xRef`.
  - `if6_cfl_diag`, `if6_sdf_cfl_diag`: `_1.re` largest Courant number (largest velocity component
    times `dt/dx`), `_1.im` largest velocity component in water (m/s), `_2._1.re` the same in air,
    `_2._1.im` number of velocity components within 1 % of the velocity guard, `_2._2.re` number
    of faces beyond the VOF limit, `_2._2.im` largest face Courant number.
- **Limits built into the step.** Velocity components are cut to `2.5*dx/dt`, VOF sub-steps 2..16x
  on its own up to face Courant 2.64, and eddy viscosity is capped at `0.08*dx^2/dt` (tracked only
  by the CFL diagnostic counters). Keep Courant <= 0.65 (`dt = 0.0015` s at `dx = 0.02` m for a dam
  break, `0.003` s at `dx = 0.04` m for a foil).
- **`cav`** (cavitation kernels only) is
  `[{"re": dpCav, "im": pReg}, [{"re": cV, "im": cC}, {"re": n0, "im": aNuc}]]`: `dpCav` is ambient
  pressure minus vapour pressure in Pa (`0.5 * 1000 * U^2 * sigma` for cavitation number `sigma`),
  `pReg` a lower bound in Pa on the pressure difference used in the rate (the validation uses 1 %
  of `0.5 * 1000 * U^2`), `cV` and `cC` the vaporization and condensation coefficients (1 and 1),
  `n0` the bubble number density per m^3 (`1e11`) and `aNuc` the nucleation vapour fraction
  (`5e-4`). Here `alpha = 0` means vapour. With `cV = cC = 0` these kernels give the same result
  as the plain SDF kernels.
- **Brick inputs** of `if0_sdf_*` (`pool`, `slots`, `coarse`, `brickDims`, `brickGeom`) are the
  `buffers.pool`, `buffers.slots`, `buffers.coarse`, `dims` and `geom` returned by
  `load_sdf_brick`. `gridOrigin` is the low corner of the grid in the brick's coordinates: cell
  `(ix, iy, iz)` has its centre at `gridOrigin + (ix + 0.5, iy + 0.5, iz + 0.5) * dxPhys`.
  `dxPhys` must equal `dx` in `cfg`. `epsSdf` is the half-width in metres of the band over which
  `chi` goes from 0 to 1; the validation runs use `0.65 * dx`. In `pose`, `quat` is
  `{"wx": {"re": w, "im": x}, "yz": {"re": y, "im": z}}` and a grid point `p` is looked up in the
  brick at `pivot + R^T (p - cg)`; the identity pose is `cg = pivot = 0`, `w = 1`,
  `demihullOffset = 0`. A brick that stores half a body is mirrored by the kernel: `symAxis` (0,
  1 or 2 for `x`, `y`, `z`; any other value for no mirror) and `symValue` in the brick's own
  `dims` and `geom` reflect points below that plane onto the stored side.
  `if0_sdf_stretched_two_level_geom` takes neither `gridOrigin` nor `dxPhys`. It takes `pos`, an
  `f32` buffer of `3*N` values holding `x, y, z` of every cell centre in the same coordinates, and
  `epsScale`, the half-width of the `chi` band as a multiple of each cell's smallest width (0.65
  in the validation runs).
- **`foils`** (`if0_sdf_two_level_craft_geom`, `if0_sdf_stretched_two_level_craft_geom`) is an array of exactly 4 records; fill unused ones
  with zeros and `active: false`. An active record is one analytic H105 foil or strut in the
  brick's coordinates. `section` is the 2D profile for unit chord. `planform` gives the span range
  and the root and tip chord in foil-local axes (`+x` chord aft, `+y` span, `+z` thickness), with
  twist in radians. `mountOrigin` and `mountQuat` place it: the identity quaternion is a
  horizontal wing along `+y`, and a roll of -90 degrees about `x` is a vertical strut pointing
  down. `symAxis` and `symValue` mirror it the way a brick is mirrored (`symAxis: -1` for no
  mirror); use `capMin: false` for a half-wing mirrored about the centreline. `csgOp` combines it
  with the hull: 0 union, 1 smooth union, 2 subtract, 3 smooth subtract, 4 intersect, 5 smooth
  intersect. `describe_solver` with `kernel=` lists every field.
- **JSON shapes.** Tuples can be nested arrays, as shown. `Complex` and `Vec3` values must be
  objects (`{"re": .., "im": ..}`, `{"x": .., "y": .., "z": ..}`).

## Kernels

Rows are in the order the stages run. "Block" kernels take the 10-float grid, "SDF" kernels the
15-float grid, "stretched" kernels the 18-float grid. Unless noted, inputs are `grid`, `dims`, `cfg` and the result is the new grid.

| Kernel | Use | What it does |
|---|---|---|
| `if1_plic_advect` | block, step stage 1 | Moves `alpha` and momentum together with geometric PLIC, using the flux left by the previous step's projection. Sub-steps on its own at high Courant number. Start of the preferred block-mask step. |
| `if2_mom_les_visc` | block, step stage 2 | Viscous and wall-friction update of velocity with a Vreman LES eddy viscosity; no advection, because `if1_plic_advect` already did it. Applies the sponge to velocity. |
| `if2_mom_sa_visc` | block, step stage 2 | The same with a one-equation Spalart-Allmaras-style eddy viscosity carried in `nuT`. |
| `if3_prgh_rhs_init` | block, step stage 3 | Writes the divergence of the predicted velocity, including buoyancy, into `rhs`, and damps `p_rgh` in sponge cells. Must run before any `if4` kernel. |
| `if4_prgh_mg` | block, step stage 4 | Pressure solve: three multigrid V-cycles starting from the current `p_rgh`. Extra inputs `s1`..`s4`. The default solver. |
| `if4_prgh_poisson_pcg` | block, step stage 4 | Pressure solve by multigrid-preconditioned conjugate gradients to a relative residual of `5e-7` (at most 150 iterations). Much slower per step than `if4_prgh_mg`; use it for the starting pressure and when a tight residual matters. |
| `if5_vel_correct` | block, step stage 5 | Subtracts the pressure gradient so the velocity is divergence-free. Last stage of the step that starts with `if1_plic_advect`. |
| `if2_mom_les_predict` | block, coupled step | Momentum predictor with second-order limited advection, viscosity and Vreman LES. First stage of the alternative step `if2_mom_*_predict`, `if3`, `if4`, `if5_vof_vel_step`. |
| `if2_mom_sa_predict` | block, coupled step | Momentum predictor with first-order upwind advection and the Spalart-Allmaras-style eddy viscosity. More diffusive than the LES predictor. |
| `if5_vof_vel_step` | block, coupled step | Last stage of the alternative step: advances `alpha` with CICSAM and MULES limiting (2 to 16 sub-steps) using the flux from the fresh pressure, then corrects the velocity. |
| `if6_two_phase_forces` | block, diagnostics | Returns water volume, kinetic energy, `x` and `z` momentum, and the pressure and friction force on `bc = -1.25` cells. |
| `if6_cfl_diag` | block, diagnostics | Returns the Courant number, peak velocities and the two clip counters. |
| `if4_prgh_poisson` | block, legacy | One Jacobi sweep of the pressure equation; needs 12 to 20 calls per step and still leaves a residual near `1e-4`. Use `if4_prgh_mg` or `if4_prgh_poisson_pcg`. |
| `if1a_cicsam_limiters` | block, legacy | First pass of split-step CICSAM-MULES advection. Use `if1_plic_advect`, or the coupled `if5_vof_vel_step`. |
| `if1b_cicsam_advance` | block, legacy | Second pass of split-step CICSAM-MULES advection. Use `if1_plic_advect`, or the coupled `if5_vof_vel_step`. |
| `if0_sdf_two_level_geom` | SDF, setup | Samples the brick at every cell and fills `phi`, `chi` and `open`; all other fields pass through. Inputs: `grid`, brick, `pose`, `dims`, `gridOrigin`, `dxPhys`, `epsSdf`. Run once before stepping. |
| `if0_sdf_two_level_craft_geom` | SDF, setup | The same with up to 4 analytic H105 foils or struts combined with the brick hull. Extra input `foils`, an array of exactly 4 records; a record with `active: false` is ignored. |
| `if2_sdf_mom_sst_predict` | SDF, step stage 1 | Momentum predictor with the k-omega SST turbulence model, a sharp no-slip boundary on the body and a wall model. Extra input `kw`; returns `out_0` (grid) and `out_1` (`kw`). The default for hulls and foils. |
| `if2_sdf_mom_les_predict` | SDF, step stage 1 | Momentum predictor with Vreman LES instead of SST. No `kw` buffer. |
| `if2_sdf_mom_sa_predict` | SDF, step stage 1 | Momentum predictor with the one-equation Spalart-Allmaras-style model: about 2.5 times cheaper per step than SST and adequate for attached flow. It over-damps long irregular waves and breaks down early in stall; use `if2_sdf_mom_sst_predict` for those. |
| `if3_sdf_prgh_rhs_init` | SDF, step stage 2 | As `if3_prgh_rhs_init`, with the body's cut faces. |
| `if4_sdf_prgh_mg` | SDF, step stage 3 | As `if4_prgh_mg`. Extra inputs `s1`..`s4`. The default solver. |
| `if4_sdf_prgh_poisson_pcg` | SDF, step stage 3 | As `if4_prgh_poisson_pcg`. |
| `if5_sdf_plic_vof_vel_step` | SDF, step stage 4 | Advances `alpha` with geometric PLIC using the flux from the fresh pressure, then corrects the velocity. The sharpest interface. |
| `if5_sdf_vof_vel_step` | SDF, step stage 4 | The same with CICSAM and MULES limiting instead of PLIC. |
| `if5_sdf_vel_correct` | SDF, step stage 4 | Velocity correction only; `alpha` does not change. Use it when the free surface should stay frozen or the whole grid is one fluid. |
| `if6_sdf_two_phase_forces` | SDF, diagnostics | Returns water volume, kinetic energy, `x` and `z` momentum, and the pressure and friction force on the SDF body. |
| `if6_sdf_forces_moments` | SDF, diagnostics | Returns water volume, kinetic energy, full 3D force `(fx, fy, fz)` and 3D moment `(mx, my, mz)` about `xRef` on the SDF body. Extra inputs `gridOrigin`, `xRef`. |
| `if6_sdf_cfl_diag` | SDF, diagnostics | Returns the Courant number, peak velocities and the two clip counters. |
| `if0_sdf_stretched_two_level_geom` | stretched, setup | `if0_sdf_two_level_geom` for a stretched grid: samples the brick at the cell centres in `pos` and fills `phi`, `chi` and `open` from each cell's own widths. Inputs: `grid`, `pos`, brick, `pose`, `dims`, `epsScale`. Run once before stepping. |
| `if0_sdf_stretched_two_level_craft_geom` | stretched, setup | `if0_sdf_two_level_craft_geom` for a stretched grid: samples the brick hull and up to 4 analytic H105 foils or struts (`foils`) at `pos`, with anisotropic 5x5 face quadrature and 5-point segment thin-foil sealing. Inputs: `grid`, `pos`, brick, `pose`, `foils`, `dims`, `epsScale`. |
| `if1_sdf_stretched_plic_advect` | stretched, PLIC stage 1 | Start-of-step consistent geometric MYC-PLIC transport of `alpha` and momentum on the 18-float grid, paired with `if2_sdf_stretched_mom_sst_visc` and `if5_sdf_stretched_vel_correct`. |
| `if2_sdf_stretched_mom_sst_predict` | stretched, step stage 1 | `if2_sdf_mom_sst_predict` for the 18-float grid. Extra input `kw`; returns `out_0` (grid) and `out_1` (`kw`). The default for hulls on stretched grids. |
| `if2_sdf_stretched_mom_sst_visc` | stretched, PLIC stage 2 | Viscous, wall-friction and k-omega SST update without velocity advection, used after `if1_sdf_stretched_plic_advect`. Extra input `kw`; returns `out_0` and `out_1`. |
| `if2_sdf_stretched_mom_sa_predict` | stretched, step stage 1 | `if2_sdf_mom_sa_predict` for the 18-float grid. |
| `if2_sdf_stretched_mom_les_predict` | stretched, step stage 1 | `if2_sdf_mom_les_predict` for the 18-float grid. |
| `if3_sdf_stretched_prgh_rhs_init` | stretched, step stage 2 | `if3_sdf_prgh_rhs_init` for the 18-float grid. |
| `if4_sdf_stretched_prgh_mg` | stretched, step stage 3 | `if4_sdf_prgh_mg` for the 18-float grid. Extra inputs `s1`..`s4`. |
| `if4_sdf_stretched_prgh_poisson_pcg` | stretched, step stage 3 | `if4_sdf_prgh_poisson_pcg` for the 18-float grid. |
| `if5_sdf_stretched_plic_vof_vel_step` | stretched, step stage 4 | `if5_sdf_plic_vof_vel_step` (coupled post-Poisson MYC-PLIC + velocity correction) for the 18-float grid. |
| `if5_sdf_stretched_vof_vel_step` | stretched, step stage 4 | `if5_sdf_vof_vel_step` (CICSAM and MULES) for the 18-float grid. |
| `if5_sdf_stretched_vel_correct` | stretched, step stage 4 | `if5_sdf_vel_correct` for the 18-float grid (last stage when starting with `if1_sdf_stretched_plic_advect`). |
| `if6_sdf_stretched_two_phase_forces` | stretched, diagnostics | `if6_sdf_two_phase_forces` for the 18-float grid. |
| `if6_sdf_stretched_forces_moments` | stretched, diagnostics | `if6_sdf_forces_moments` for the 18-float grid. Inputs: `grid`, `pos`, `dims`, `cfg`, `xRef`. |
| `if4_sdf_prgh_poisson` | SDF, legacy | One Jacobi pressure sweep. Use `if4_sdf_prgh_mg` or `if4_sdf_prgh_poisson_pcg`. |
| `if1a_sdf_cicsam_limiters` | SDF, legacy | First pass of split-step CICSAM-MULES advection. Use `if5_sdf_plic_vof_vel_step` or `if5_sdf_vof_vel_step`. |
| `if1b_sdf_cicsam_advance` | SDF, legacy | Second pass of split-step CICSAM-MULES advection. Use `if5_sdf_plic_vof_vel_step` or `if5_sdf_vof_vel_step`. |
| `if2_sdf_mom_les_cav_predict` | SDF, cavitation | `if2_sdf_mom_les_predict` with eddy viscosity reduced in the liquid-vapour mixture. Extra input `cav`. |
| `if2_sdf_mom_sst_cav_predict` | SDF, cavitation | `if2_sdf_mom_sst_predict` with the same reduction. Extra inputs `kw`, `cav`; returns `out_0`, `out_1`. |
| `if4_sdf_prgh_mg_cav` | SDF, cavitation | `if4_sdf_prgh_mg` with the phase-change source in the pressure equation. Extra inputs `cav`, `s1`..`s4`. |
| `if4_sdf_prgh_poisson_pcg_cav` | SDF, cavitation | `if4_sdf_prgh_poisson_pcg` with the phase-change source. Extra input `cav`. |
| `if5_sdf_cav_vof_vel_step` | SDF, cavitation | `if5_sdf_vof_vel_step` followed by Schnerr-Sauer vaporization and condensation of `alpha`. Extra input `cav`. |

## Pipeline

Tank or box with whole-cell solids (block-mask):

1. Write the 10-float grid: walls, floor and any atmosphere layer in `bc`, `alpha`, `gz`, zero
   velocity and pressure. `write_buffer` takes at most 64 KB per call (1,638 cells), so write
   larger grids in pieces with `element_offset`, or put the array in a file and use `load_file`.
2. Allocate `s1`..`s4`.
3. If the start is not hydrostatic (see Conventions), run `if3_prgh_rhs_init` then
   `if4_prgh_poisson_pcg` once.
4. Each time step: `if1_plic_advect`, `if2_mom_les_visc` (or `if2_mom_sa_visc`),
   `if3_prgh_rhs_init`, `if4_prgh_mg`, `if5_vel_correct`.
5. Every 10 to 50 steps run `if6_cfl_diag` and `if6_two_phase_forces`.

Hull or foil from an SDF brick:

1. Load the brick with `load_sdf_brick`. When the user names a brick, find it among the opened
   files listed by `stage_info` and pass that name; do not search the local disk. Choose `dx`,
   `dims` and `gridOrigin` so the grid surrounds the body with room around it.
2. Write the 15-float grid: tank `bc` (walls `-1`, sponge ramps at the inlet and outlet,
   atmosphere `-2` on top), `gz` with `z_ref` at the still-water level, `alpha = 1` where
   `gz < 0`, `u = uInf` in fluid and atmosphere cells, and `10, 0` and `1, 1, 1` in the `phi`,
   `chi` and `open` slots.
3. Run `if0_sdf_two_level_geom` (or `if0_sdf_two_level_craft_geom`) once. The first time step sets
   the velocity inside the body to zero.
4. Allocate `s1`..`s4`, and `kw` for SST.
5. Each time step: `if2_sdf_mom_sst_predict`, `if3_sdf_prgh_rhs_init`, `if4_sdf_prgh_mg`,
   `if5_sdf_plic_vof_vel_step`.
6. Read forces with `if6_sdf_two_phase_forces` (or 3D forces and moments with
   `if6_sdf_forces_moments`) and watch `if6_sdf_cfl_diag`.

Hull on a stretched grid: the same with the 18-float grid. Choose the widths along each axis,
small near the body and the free surface and growing by at most about 15 to 25 % per cell toward
the tank walls. For open-water hull resistance, make the water deep enough that the depth Froude
number `uInf / sqrt(9.81 * depth)` stays below about 0.45, put the side walls at least `0.75 * L`
from the centreline so the Kelvin wake clears the stern before reflecting, and ramp `bc` smoothly
(for example cubically to `0.65`) in the upstream and downstream sponges. Write the widths and
the matching `gz` into every cell and the cell centres into `pos`, then run
`if0_sdf_stretched_two_level_geom` (or `if0_sdf_stretched_two_level_craft_geom` with `foils`) once.
When starting impulsively at `uInf`, zero `u, v, w` where `phi <= 0`, run about 12 frozen-surface
projection sweeps (`if3_sdf_stretched_prgh_rhs_init`, `if4_sdf_stretched_prgh_mg`,
`if5_sdf_stretched_vel_correct`) and reset `p_rgh` and `p_prev` to zero so the initial flow diverts
around the hull without throwing a startup wave. Allocate `kw` for SST. Each time step either run
`if2_sdf_stretched_mom_sst_predict` (or `sa` / `les`), `if3_sdf_stretched_prgh_rhs_init`,
`if4_sdf_stretched_prgh_mg`, `if5_sdf_stretched_plic_vof_vel_step` (or
`if5_sdf_stretched_vof_vel_step`), or start with consistent PLIC: `if1_sdf_stretched_plic_advect`,
`if2_sdf_stretched_mom_sst_visc`,
`if3_sdf_stretched_prgh_rhs_init`, `if4_sdf_stretched_prgh_mg`, `if5_sdf_stretched_vel_correct`.
Read forces with `if6_sdf_stretched_two_phase_forces` (or 3D forces and moments with
`if6_sdf_stretched_forces_moments`) and average over a full wave period once
the wake settles (about `3 * L / uInf`). There is no stretched form of the cavitation kernels or
the CFL diagnostic.

For cavitation on a fully submerged body, replace the stages in step 5 by
`if2_sdf_mom_les_cav_predict` (or `if2_sdf_mom_sst_cav_predict`), `if3_sdf_prgh_rhs_init`,
`if4_sdf_prgh_mg_cav`, `if5_sdf_cav_vof_vel_step`.

In every case pass `"out": {"out": <grid id>}` so each result goes back into your `f32` buffer.
Naming the input buffer as the output is safe: a kernel reads the old contents, and the new
contents replace them when it finishes. Put whole time steps in one `run_batch`.

## Worked example

Block-mask part. A box of `4 x 1 x 6` cells of 0.05 m; `ny = 1` makes it two-dimensional, and the
wall layer at `iz = 0` is both floor and lid. A `2 x 2` block of water (`ix` = 1, 2 and `iz` = 3,
4; volume `4 * 0.05^3 = 5e-4` m^3) hangs in air and is let go. `z_ref = 0`, so `gz = 9.81 * z`
and the starting `p_rgh = 0` is not in balance: one pressure solve fixes that. Then two steps of
0.002 s. A body in free fall gains downward momentum at the rate of its weight less buoyancy,
`998.8 * 5e-4 * 9.81 = 4.90` N, so after 0.004 s the `z` momentum is `-0.0196` kg m/s. Its kinetic
energy is `0.5 * 0.5 kg * (9.81 * 0.004)^2 = 3.85e-4` J. The computed values are about 0.5 %
smaller in magnitude; the checks allow 1 % and 2 %. The water volume must not change.

SDF part. A tank of `6 x 1 x 4` cells of 0.1 m with a wall at `ix = 0` and a floor at `iz = 0`. A
bulkhead from an SDF brick (solid where `|x - 0.35| < 0.06`, the cell column `ix = 3`) divides it.
The left side (`ix` = 1, 2) holds water 0.2 m deep (`iz` = 1, 2); the right side is air.
`z_ref = 0.3` is the water level, so `p_rgh = 0` is hydrostatic. The water pushes the bulkhead
toward `+x` with `(rho_water - rho_air) * g * h^2 / 2` per metre of width:
`998.8 * 9.81 * 0.2^2 / 2 * 0.1 = 19.5965` N. One step of the SDF pipeline must leave the water at
rest and the force unchanged. The brick is written by hand here to keep the example
self-contained: it has no fine level (`blockSize = 0`, `slots = [-1]`), and its coarse level is a
`4 x 4 x 4` lattice of quadratic B-spline coefficients holding the linear distance `x - 0.41`,
mirrored about `x = 0.35` by `symAxis = 0`. A real hull comes from `load_sdf_brick` instead.

Stretched part. The same tank, bulkhead and brick on a stretched grid: the two water layers are
0.05 m and 0.15 m thick instead of 0.1 m each. That is far steeper than the 15 to 25 % per cell
advised above, which does not matter for water at rest. The water is still 0.2 m deep
with its surface on a cell face, so the volume and the force on the bulkhead must be the same as
on the uniform grid, and one step must leave the water at rest.

The three grids are `@data:tank`, `@data:sdf` and `@data:sgrid`. `@data:` arrays live in
`interfoam.guide.data.json` beside this guide in laminate-physics and are not shipped with the
plugin, so build your own: each step's note gives the rule and one cell.

```json lamp-example
[
  {"note": "Block-mask grid: 4 x 1 x 6 cells, 10 floats each.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 240},
   "save": {"tank": "id"}},

  {"note": "@data:tank is 240 values, 10 per cell (alpha, nuT, gz, bc, u, v, w, p_rgh, p_prev, rhs), iz fastest. gz = 9.81 * (iz + 0.5) * 0.05. bc = -1 for iz = 0, else 0. alpha = 1 for ix = 1, 2 and iz = 3, 4, else 0. Every other value is 0. Cell (ix 1, iz 3) is 1, 0, 1.71675, 0, 0, 0, 0, 0, 0, 0.",
   "tool": "write_buffer", "arguments": {"id": "$tank", "values": "@data:tank"}},

  {"note": "Multigrid scratch for levels (2,1,3), (1,1,2), (1,1,1), (1,1,1).",
   "tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 6},
   "save": {"s1": "id"}},

  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 2},
   "save": {"s2": "id"}},

  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1},
   "save": {"s3": "id"}},

  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1},
   "save": {"s4": "id"}},

  {"note": "Starting pressure that matches the starting alpha.",
   "tool": "run_batch", "arguments": {"calls": [
    {"bundle": "interfoam", "kernel": "if3_prgh_rhs_init", "out": {"out": "$tank"},
     "inputs": {"grid": "$tank", "dims": [4, [1, 6]],
       "cfg": [{"re": 0.002, "im": 0.05}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
    {"bundle": "interfoam", "kernel": "if4_prgh_poisson_pcg", "out": {"out": "$tank"},
     "inputs": {"grid": "$tank", "dims": [4, [1, 6]],
       "cfg": [{"re": 0.002, "im": 0.05}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}}]},
   "expect": {"faultBits": 0}},

  {"note": "Time step 1 of the block-mask pipeline, each result written back to the grid.",
   "tool": "run_batch", "arguments": {"calls": [
    {"bundle": "interfoam", "kernel": "if1_plic_advect", "out": {"out": "$tank"},
     "inputs": {"grid": "$tank", "dims": [4, [1, 6]],
       "cfg": [{"re": 0.002, "im": 0.05}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
    {"bundle": "interfoam", "kernel": "if2_mom_les_visc", "out": {"out": "$tank"},
     "inputs": {"grid": "$tank", "dims": [4, [1, 6]],
       "cfg": [{"re": 0.002, "im": 0.05}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
    {"bundle": "interfoam", "kernel": "if3_prgh_rhs_init", "out": {"out": "$tank"},
     "inputs": {"grid": "$tank", "dims": [4, [1, 6]],
       "cfg": [{"re": 0.002, "im": 0.05}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
    {"bundle": "interfoam", "kernel": "if4_prgh_mg", "out": {"out": "$tank"},
     "inputs": {"grid": "$tank", "dims": [4, [1, 6]],
       "s1": "$s1", "s2": "$s2", "s3": "$s3", "s4": "$s4",
       "cfg": [{"re": 0.002, "im": 0.05}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
    {"bundle": "interfoam", "kernel": "if5_vel_correct", "out": {"out": "$tank"},
     "inputs": {"grid": "$tank", "dims": [4, [1, 6]],
       "cfg": [{"re": 0.002, "im": 0.05}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}}]},
   "expect": {"faultBits": 0}},

  {"note": "Time step 2.",
   "tool": "run_batch", "arguments": {"calls": [
    {"bundle": "interfoam", "kernel": "if1_plic_advect", "out": {"out": "$tank"},
     "inputs": {"grid": "$tank", "dims": [4, [1, 6]],
       "cfg": [{"re": 0.002, "im": 0.05}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
    {"bundle": "interfoam", "kernel": "if2_mom_les_visc", "out": {"out": "$tank"},
     "inputs": {"grid": "$tank", "dims": [4, [1, 6]],
       "cfg": [{"re": 0.002, "im": 0.05}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
    {"bundle": "interfoam", "kernel": "if3_prgh_rhs_init", "out": {"out": "$tank"},
     "inputs": {"grid": "$tank", "dims": [4, [1, 6]],
       "cfg": [{"re": 0.002, "im": 0.05}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
    {"bundle": "interfoam", "kernel": "if4_prgh_mg", "out": {"out": "$tank"},
     "inputs": {"grid": "$tank", "dims": [4, [1, 6]],
       "s1": "$s1", "s2": "$s2", "s3": "$s3", "s4": "$s4",
       "cfg": [{"re": 0.002, "im": 0.05}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
    {"bundle": "interfoam", "kernel": "if5_vel_correct", "out": {"out": "$tank"},
     "inputs": {"grid": "$tank", "dims": [4, [1, 6]],
       "cfg": [{"re": 0.002, "im": 0.05}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}}]},
   "expect": {"faultBits": 0}},

  {"note": "After 0.004 s: volume, kinetic energy, z momentum, x momentum.",
   "tool": "run_kernel", "arguments": {
     "bundle": "interfoam", "kernel": "if6_two_phase_forces",
     "inputs": {"grid": "$tank", "dims": [4, [1, 6]],
       "cfg": [{"re": 0.002, "im": 0.05}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
   "expect": {"outputs.out._1.re": {"approx": 0.0005, "rel": 1e-5},
              "outputs.out._1.im": {"approx": 0.000385, "rel": 0.02},
              "outputs.out._2._1.im": {"approx": -0.0196, "rel": 0.01},
              "outputs.out._2._1.re": {"approx": 0.0, "abs": 1e-6}}},

  {"note": "Courant number about 0.0016; neither clip counter fired.",
   "tool": "run_kernel", "arguments": {
     "bundle": "interfoam", "kernel": "if6_cfl_diag",
     "inputs": {"grid": "$tank", "dims": [4, [1, 6]],
       "cfg": [{"re": 0.002, "im": 0.05}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
   "expect": {"outputs.out._1.re": {"min": 0.001, "max": 0.002},
              "outputs.out._2._1.im": 0, "outputs.out._2._2.re": 0}},

  {"note": "SDF grid: 6 x 1 x 4 cells, 15 floats each.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 360},
   "save": {"sdf": "id"}},

  {"note": "@data:sdf is 360 values, 15 per cell in the order of the SDF cell, iz fastest. gz = 9.81 * ((iz + 0.5) * 0.1 - 0.3). bc = -1 for ix = 0 or iz = 0, else 0. alpha = 1 for ix = 1, 2 and iz = 1, 2, else 0. phi, chi and open hold the placeholders 10, 0, 1, 1, 1 until if0 runs. Every other value is 0. Cell (ix 1, iz 1) is 1, 0, -1.4715, 0, 10, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1.",
   "tool": "write_buffer", "arguments": {"id": "$sdf", "values": "@data:sdf"}},

  {"note": "Brick coarse level, 4 x 4 x 4: value x - 0.41 at x = -0.05, 0.35, 0.75, 1.15.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 64},
   "save": {"coarse": "id"}},

  {"tool": "write_buffer", "arguments": {"id": "$coarse", "values": [
    -0.46, -0.46, -0.46, -0.46, -0.46, -0.46, -0.46, -0.46,
    -0.46, -0.46, -0.46, -0.46, -0.46, -0.46, -0.46, -0.46,
    -0.06, -0.06, -0.06, -0.06, -0.06, -0.06, -0.06, -0.06,
    -0.06, -0.06, -0.06, -0.06, -0.06, -0.06, -0.06, -0.06,
    0.34, 0.34, 0.34, 0.34, 0.34, 0.34, 0.34, 0.34,
    0.34, 0.34, 0.34, 0.34, 0.34, 0.34, 0.34, 0.34,
    0.74, 0.74, 0.74, 0.74, 0.74, 0.74, 0.74, 0.74,
    0.74, 0.74, 0.74, 0.74, 0.74, 0.74, 0.74, 0.74]}},

  {"note": "Empty fine level: an unused pool and one slot marked -1.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 8},
   "save": {"pool": "id"}},

  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1},
   "save": {"slots": "id"}},

  {"tool": "write_buffer", "arguments": {"id": "$slots", "values": [-1]}},

  {"note": "Sample the body into the grid: fills phi, chi and open.",
   "tool": "run_kernel", "arguments": {
     "bundle": "interfoam", "kernel": "if0_sdf_two_level_geom",
     "out": {"out": "$sdf"},
     "inputs": {"grid": "$sdf", "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
       "brickDims": {"nx": 1, "ny": 1, "nz": 1, "blockSize": 0, "bdx": 1, "bdy": 1, "bdz": 1,
                     "cnx": 2, "cny": 2, "cnz": 2, "symAxis": 0},
       "brickGeom": {"fineOrigin": {"x": 0, "y": 0, "z": 0},
                     "fineSpacing": {"x": 1, "y": 1, "z": 1},
                     "coarseOrigin": {"x": 0.35, "y": 0, "z": 0},
                     "coarseSpacing": {"x": 0.4, "y": 1, "z": 1}, "symValue": 0.35},
       "pose": {"cg": {"x": 0, "y": 0, "z": 0}, "pivot": {"x": 0, "y": 0, "z": 0},
                "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}},
                "demihullOffset": 0},
       "dims": [6, [1, 4]], "gridOrigin": {"x": 0, "y": 0, "z": 0}, "dxPhys": 0.1,
       "epsSdf": 0.065}},
   "expect": {"faultBits": 0}},

  {"note": "Cell (ix 2, iz 1) starts at value 135, cell (ix 3, iz 1) at value 195.",
   "tool": "read_buffer", "arguments": {"id": "$sdf"},
   "expect": {"values.139": {"approx": 0.04, "abs": 1e-5},
              "values.147": {"approx": 0.0, "abs": 1e-6},
              "values.199": {"approx": -0.06, "abs": 1e-5},
              "values.200": {"min": 0.99, "max": 1.0}}},

  {"note": "Water volume 0.004 m^3, at rest, and 19.5965 N on the bulkhead toward +x.",
   "tool": "run_kernel", "arguments": {
     "bundle": "interfoam", "kernel": "if6_sdf_two_phase_forces",
     "inputs": {"grid": "$sdf", "dims": [6, [1, 4]],
       "cfg": [{"re": 0.002, "im": 0.1}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
   "expect": {"outputs.out._1.re": {"approx": 0.004, "rel": 1e-5},
              "outputs.out._1.im": {"approx": 0.0, "abs": 1e-9},
              "outputs.out._2._2.re": {"approx": 19.5965, "rel": 1e-4}}},

  {"note": "k-omega buffer for the SST predictor: 2 floats per cell, left at zero.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 48},
   "save": {"kw": "id"}},

  {"note": "One time step of the SDF pipeline; s1..s4 have the right lengths for this grid too.",
   "tool": "run_batch", "arguments": {"calls": [
    {"bundle": "interfoam", "kernel": "if2_sdf_mom_sst_predict",
     "out": {"out_0": "$sdf", "out_1": "$kw"},
     "inputs": {"grid": "$sdf", "dims": [6, [1, 4]],
       "kw": "$kw",
       "cfg": [{"re": 0.002, "im": 0.1}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
    {"bundle": "interfoam", "kernel": "if3_sdf_prgh_rhs_init", "out": {"out": "$sdf"},
     "inputs": {"grid": "$sdf", "dims": [6, [1, 4]],
       "cfg": [{"re": 0.002, "im": 0.1}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
    {"bundle": "interfoam", "kernel": "if4_sdf_prgh_mg", "out": {"out": "$sdf"},
     "inputs": {"grid": "$sdf", "dims": [6, [1, 4]],
       "s1": "$s1", "s2": "$s2", "s3": "$s3", "s4": "$s4",
       "cfg": [{"re": 0.002, "im": 0.1}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
    {"bundle": "interfoam", "kernel": "if5_sdf_plic_vof_vel_step", "out": {"out": "$sdf"},
     "inputs": {"grid": "$sdf", "dims": [6, [1, 4]],
       "cfg": [{"re": 0.002, "im": 0.1}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}}]},
   "expect": {"faultBits": 0}},

  {"note": "Still water stays still: same volume, no kinetic energy, same force.",
   "tool": "run_kernel", "arguments": {
     "bundle": "interfoam", "kernel": "if6_sdf_two_phase_forces",
     "inputs": {"grid": "$sdf", "dims": [6, [1, 4]],
       "cfg": [{"re": 0.002, "im": 0.1}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
   "expect": {"outputs.out._1.re": {"approx": 0.004, "rel": 1e-5},
              "outputs.out._1.im": {"approx": 0.0, "abs": 1e-9},
              "outputs.out._2._2.re": {"approx": 19.5965, "rel": 1e-4}}},

  {"tool": "run_kernel", "arguments": {
     "bundle": "interfoam", "kernel": "if6_sdf_cfl_diag",
     "inputs": {"grid": "$sdf", "dims": [6, [1, 4]],
       "cfg": [{"re": 0.002, "im": 0.1}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
   "expect": {"outputs.out._1.re": {"approx": 0.0, "abs": 1e-6}, "outputs.out._2._1.im": 0}},

  {"note": "Stretched grid: the same 6 x 1 x 4 tank, 18 floats per cell.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 432},
   "save": {"sgrid": "id"}},

  {"note": "@data:sgrid is 432 values, 18 per cell: the 15 values of @data:sdf, then dx, dy, dz. dx = dy = 0.1 and dz is the layer thickness 0.1, 0.05, 0.15, 0.1 for iz = 0..3. gz is taken at each layer's centre (z = 0.05, 0.125, 0.225, 0.35): -2.4525, -1.71675, -0.73575, 0.4905. Cell (ix 1, iz 1) is 1, 0, -1.71675, 0, 10, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0.1, 0.1, 0.05.",
   "tool": "write_buffer", "arguments": {"id": "$sgrid", "values": "@data:sgrid"}},

  {"note": "Cell centres x, y, z, one column of 4 cells per line.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 72},
   "save": {"pos": "id"}},

  {"tool": "write_buffer", "arguments": {"id": "$pos", "values": [
  0.05, 0.05, 0.05, 0.05, 0.05, 0.125, 0.05, 0.05, 0.225, 0.05, 0.05, 0.35,
  0.15, 0.05, 0.05, 0.15, 0.05, 0.125, 0.15, 0.05, 0.225, 0.15, 0.05, 0.35,
  0.25, 0.05, 0.05, 0.25, 0.05, 0.125, 0.25, 0.05, 0.225, 0.25, 0.05, 0.35,
  0.35, 0.05, 0.05, 0.35, 0.05, 0.125, 0.35, 0.05, 0.225, 0.35, 0.05, 0.35,
  0.45, 0.05, 0.05, 0.45, 0.05, 0.125, 0.45, 0.05, 0.225, 0.45, 0.05, 0.35,
  0.55, 0.05, 0.05, 0.55, 0.05, 0.125, 0.55, 0.05, 0.225, 0.55, 0.05, 0.35]}},

  {"note": "Sample the same brick at the cell centres.",
   "tool": "run_kernel", "arguments": {
     "bundle": "interfoam", "kernel": "if0_sdf_stretched_two_level_geom",
     "out": {"out": "$sgrid"},
     "inputs": {"grid": "$sgrid", "pos": "$pos", "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
       "brickDims": {"nx": 1, "ny": 1, "nz": 1, "blockSize": 0, "bdx": 1, "bdy": 1, "bdz": 1,
         "cnx": 2, "cny": 2, "cnz": 2, "symAxis": 0},
       "brickGeom": {"fineOrigin": {"x": 0, "y": 0, "z": 0}, "fineSpacing": {"x": 1, "y": 1, "z": 1},
         "coarseOrigin": {"x": 0.35, "y": 0, "z": 0}, "coarseSpacing": {"x": 0.4, "y": 1, "z": 1},
         "symValue": 0.35},
       "pose": {"cg": {"x": 0, "y": 0, "z": 0}, "pivot": {"x": 0, "y": 0, "z": 0},
         "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}}, "demihullOffset": 0},
       "dims": [6, [1, 4]], "epsScale": 0.65}},
   "expect": {"faultBits": 0}},

  {"note": "Cell (ix 2, iz 1) starts at value 162: phi 0.04, chi 0 (the band is 0.65 * 0.05 m), dz 0.05. Cell (ix 3, iz 1) starts at 234.",
   "tool": "read_buffer", "arguments": {"id": "$sgrid"},
   "expect": {"values.166": {"approx": 0.04, "abs": 1e-5},
              "values.167": {"approx": 0.0, "abs": 1e-6},
              "values.179": {"approx": 0.05, "abs": 1e-6},
              "values.238": {"approx": -0.06, "abs": 1e-5},
              "values.239": {"min": 0.99, "max": 1.0}}},

  {"note": "One time step of the stretched pipeline; dx in cfg is the finest width.",
   "tool": "run_batch", "arguments": {"calls": [
    {"bundle": "interfoam", "kernel": "if2_sdf_stretched_mom_sa_predict", "out": {"out": "$sgrid"},
     "inputs": {"grid": "$sgrid", "dims": [6, [1, 4]],
       "cfg": [{"re": 0.002, "im": 0.05}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
    {"bundle": "interfoam", "kernel": "if3_sdf_stretched_prgh_rhs_init", "out": {"out": "$sgrid"},
     "inputs": {"grid": "$sgrid", "dims": [6, [1, 4]],
       "cfg": [{"re": 0.002, "im": 0.05}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
    {"bundle": "interfoam", "kernel": "if4_sdf_stretched_prgh_mg", "out": {"out": "$sgrid"},
     "inputs": {"grid": "$sgrid", "dims": [6, [1, 4]],
       "s1": "$s1", "s2": "$s2", "s3": "$s3", "s4": "$s4",
       "cfg": [{"re": 0.002, "im": 0.05}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
    {"bundle": "interfoam", "kernel": "if5_sdf_stretched_vof_vel_step", "out": {"out": "$sgrid"},
     "inputs": {"grid": "$sgrid", "dims": [6, [1, 4]],
       "cfg": [{"re": 0.002, "im": 0.05}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}}]},
   "expect": {"faultBits": 0}},

  {"note": "Same volume and force as on the uniform grid, and the water is still at rest.",
   "tool": "run_kernel", "arguments": {
     "bundle": "interfoam", "kernel": "if6_sdf_stretched_two_phase_forces",
     "inputs": {"grid": "$sgrid", "dims": [6, [1, 4]],
       "cfg": [{"re": 0.002, "im": 0.05}, [{"re": 0, "im": 1}, {"re": 0.78, "im": 0.58}]]}},
   "expect": {"outputs.out._1.re": {"approx": 0.004, "rel": 1e-5},
              "outputs.out._1.im": {"approx": 0.0, "abs": 1e-9},
              "outputs.out._2._2.re": {"approx": 19.5965, "rel": 1e-4}}}
]
```

## Viewing results

- `open_view_field` needs one scalar per cell, and the grid has 10, 15 or 18. Copy the field out
  first: read the grid with `read_buffer`, keep every 10th (15th, 18th) value starting at the
  field's position (0 for `alpha`; 7 for `p_rgh` in a block-mask grid, 9 in the others), and
  `write_buffer` them into a new `f32` buffer of length `N`. `read_buffer` returns at most 64 KB
  per call, so read large grids in pieces with `element_offset` and `count`, or `save_buffer` the
  grid and slice the file.
- Free surface: `open_view_field(buffer=<alpha>, dims=[nx, ny, nz], layout='xyz', mode='slice2d',
  axis='y', colormap='ocean', min=0, max=1)`. `layout='xyz'` matches this bundle's cell order; the
  default `'zyx'` scrambles the picture.
- Histories: plot water volume, kinetic energy and the body force from the diagnostics against
  time with `open_view_plot` or `append_plot_points`. The MARIN dam-break validation requires the
  water volume to drift by less than 0.1 %.
- The SDF body can be rendered from the same brick buffers with the `sdf_raymarch` bundle.

## Pitfalls

- **Legacy kernels.** `if4_prgh_poisson`, `if4_sdf_prgh_poisson`, `if1a_cicsam_limiters`,
  `if1b_cicsam_advance`, `if1a_sdf_cicsam_limiters` and `if1b_sdf_cicsam_advance` are kept only to
  reproduce old results. The Jacobi sweep is 5 to 80 times slower than the multigrid kernels, and
  split-step CICSAM damps waves 4 to 6 times more than PLIC. Do not use them.
- **Block-mask bodies are staircases.** A curved body made of `-1.25` cells has the wrong shape
  (14 to 20 % buoyancy error on a sphere). Even on a box the force is biased: it uses the pressure
  at the centre of the neighbouring fluid cell, so the buoyancy of a submerged box of height `H`
  comes out as that of a box of height `H + dx`. Use the SDF kernels whenever the force on a body
  matters.
- **Pressure not in balance at the start.** If `p_rgh` does not match `alpha` and `gz` when
  `if1_plic_advect` first runs, that step moves water with a wrong flux. The falling block above
  loses 0.04 % of its volume in the first step without the starting solve, and none with it.
- **`if4_prgh_mg` relies on a warm start.** It does three cycles from the current `p_rgh`, which
  is enough when the pressure changes little from step to step. From a pressure that is far off
  it is not: a still tank started at `p_rgh = 0` with `z_ref` on the floor shows velocities near
  0.03 m/s in the first step and loses 0.17 % of its water before it settles. Solve the starting
  pressure with `if4_prgh_poisson_pcg`.
- **Sign of `gz`.** `gz` grows upward and is negative below `z_ref`. With sponge cells, a `z_ref`
  that is not the still-water level makes the sponges fill or drain the tank.
- **Missing walls.** The grid wraps, so a tank without a wall layer on some axis is connected to
  its own far side.
- **Atmosphere cells belong on top.** A `-2` cell copies velocity from the cell below it and lets
  no water through. It is not an outflow boundary for water; use sponge cells for that.
- **Clipping is silent.** A velocity component above `2.5*dx/dt` is cut with `faultBits` still 0.
  Run `if6_cfl_diag` (or `if6_sdf_cfl_diag`) and reduce `dt` when a counter is not 0. The velocity
  guard is tighter than the VOF limit, so the velocity counter is the one that normally fires.
- **Resolution on foils.** In the validation study an H105 foil with a strut needed about 48
  cells per chord; at 16 and 32 cells its lift-to-drag ratio was roughly 50 % and 20 % low. That
  was measured on one foil only.
- **Forces are `x` and `z` only.** There is no side force and no moment output.
- **SST returns two buffers.** Pass `"out": {"out_0": <grid>, "out_1": <kw>}`. A `kw` buffer that
  is replaced by a fresh zero buffer restarts the turbulence model from the free-stream value.
- **Cavitation kernels on a free surface.** They treat `alpha = 0` as vapour that condenses when
  the pressure is above vapour pressure, so the air above a free surface turns into water. Use
  them only for a fully submerged body with no air in the grid.
- **Unreadable output buffer.** Without `out`, a kernel returns a new struct buffer that
  `read_buffer` refuses. It can still be passed to the next kernel. To read values, send results
  into an `f32` buffer of length `10*N`, `15*N` or `18*N` through `out`.
- **Stretched and uniform grids do not mix.** A 15-float grid passed to a `*_sdf_stretched_*`
  kernel, or an 18-float grid to any other kernel, is read with the wrong stride and no error.
  `if6_sdf_cfl_diag` cannot read the 18-float grid, so a stretched run has no clip counters:
  work out the Courant number from the velocities and each cell's own widths.
- **`dx` in three places.** `cfg`, `dxPhys` of `if0_sdf_*` and the `gz` values must all use the
  same cell size.
