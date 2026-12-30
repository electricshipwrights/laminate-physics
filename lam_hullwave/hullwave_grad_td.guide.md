---
title: Differentiable Time-Domain 6-DOF Cut-Cell Seakeeping
category: Adjoint Optimization (@grad)
summary: Time-domain 6-DOF cut-cell potential-flow seakeeping of an SDF-brick hull in regular or irregular waves with implicit added mass and Revolve @grad shape gradients.
---

# Differentiable Time-Domain 6-DOF Cut-Cell Seakeeping (`hullwave_grad_td`)

Evolves a free-surface potential-flow wave tank coupled to a 6-DOF rigid hull represented by a
two-level `SDFBrick`, using HullWave Algorithm 10.1: moving-waterline cut-cell assembly on a
stretched sigma grid, implicit modal added-mass solves `A[:, j]`, acceleration potential `psi_0`,
directional finite-depth Airy incident waves with optional hull transparency fade-in (`tFade`),
5-point Fornberg Zakharov free-surface RK2 Heun integration, and exact `Solver.evolve` Revolve
checkpointing for reverse-mode `@grad` shape and parameter optimization.

Both `F64` (high-precision CPU/verification) and native `F32` (fast Apple Metal GPU) kernels are
provided. No steady Kelvin DtN matrix inversion is required; only the 3D `grid` and 2D `fsGrid`
stencil tables are needed.

## Conventions

- **Frame and units.** SI units (m, s, kg, N, rad). `+x` points to the bow, `+y` to port, `+z` up.
  Still water is `z = 0` and the flat bottom is `z = -h`. The grid travels with the hull at
  `phys.uFrame` m/s toward `+x`.
- **`grid` and `fsGrid` buffers.** Identical layout to `hullwave_grad`: `grid` has 29 floats per
  cell (`N = NX * NY * NZ`, index `(ix*NY + iy)*NZ + iz`, `NZ >= 5`); `fsGrid` has 24 floats per
  surface column (`NF = NX * NY`, index `ix*NY + iy`). Use `f64` buffers for `*_f64` kernels and
  `f32` buffers for `*_f32` kernels.
- **Wave state `u0`.** `NF` complex pairs `(eta, phiS)` packed as `2 * NF` floats: free-surface
  elevation `eta` (m) and surface velocity potential `phiS` (`m^2/s`). Zero for calm water, or
  pre-superposed linear Airy waves at `t = 0`.
- **`waves` buffer.** `NW >= 1` directional finite-depth Airy wave components, 6 floats each:
  `(amp, k, omega, cosB, sinB, phase)`. Heading follows `+x = bow`, so head seas traveling in `-x`
  have `cosB = -1, sinB = 0`. Set `amp = 0` and `phys.waveScale = 0` for calm water.
- **`wSig` and `dims`.** `wSig` is the 5-weight nested pair `[w0, [w1, [w2, [w3, w4]]]]` for
  one-sided `d/dsig` at the free surface. `dims` is `[NX, [NY, NZ]]`.
- **`phys`.** `{h, rho, grav, uFrame, upwind, waveScale, tFade, pcgMaxIt}`. `pcgTol` is a separate
  `f64` parameter (even for `*_f32` kernels) so finite-difference checks do not perturb solver
  tolerance.
- **`rigid0` and `rigidCfg`.** Standard `stdlib.rigid6dof` 6-DOF state (`cg`, `quat`, `vel`,
  `omega`, `accEff`, `alphaBEff`, `limitHits`) and configuration (`mass`, `inertiaB`, `gravity`,
  `gammaRelax`, `omegaMoor`, `fTare`, `mTare`, `posLim`, `cgRef`, `dofMask`). Active DOF bitmask:
  `1 = surge, 2 = sway, 4 = heave, 8 = roll, 16 = pitch, 32 = yaw` (`0` = fixed pose, `20` =
  heave + pitch, `63` = all 6 DOFs). Inactive DOFs skip their modal added-mass solve.
- **Hull brick.** Two-level `SDFBrick` (`pool`, `slots`, `coarse`, `brickDims`, `brickGeom`) plus
  body-frame `pivot` and catamaran `demiOff` (`0` for a monohull).
- **Outputs.** `hw_grad_td_evolve_*` returns `{cg, rpy, vel, omega, meanForce, meanMoment,
  meanMotSq, meanAccSq, limitHits}`, where `meanForce` is the fluid force on the hull (so added
  surge resistance is `-meanForce.x`), `meanMotSq = (meanHeaveSq, meanRollSq, meanPitchSq)`, and
  `meanAccSq = (meanAxSq, meanAySq, meanAzSq)` averaged over `step >= avgStartStep`.
  `hw_grad_td_step_*` returns one RK2 step `{u, rigid, t, force, moment}` for streaming histories.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `hw_grad_td_step_f64` | forward, `f64` | Advances `(u, rigid, t)` by one RK2 Heun time step in `f64` and returns the updated free surface, 6-DOF state, and fluid wrench `(force, moment)` for host-side time-history recording. |
| `hw_grad_td_step_f32` | forward, `f32` | Native `f32` single-step RK2 counterpart of `hw_grad_td_step_f64` for fast Apple Metal GPU time-series rollouts. |
| `hw_grad_td_evolve_f64` | `@grad`, `f64` | Runs `steps` coupled 6-DOF RK2 time steps inside Revolve `Solver.evolve` in `f64`, returning final pose/velocities and window-averaged forces, squared motions, and squared accelerations with exact reverse-mode gradients wrt the `SDFBrick` and inputs. |
| `hw_grad_td_evolve_f32` | `@grad`, `f32` | Native `f32` Revolve `@grad` counterpart of `hw_grad_td_evolve_f64` for fast GPU seakeeping optimization. |

## Pipeline

1. **Hull brick.** Bake a watertight hull mesh with `sdf_mesh_bake` or `hull_cad` (or load one with
   `load_sdf_brick`). Keep `f32` buffers for `*_f32` kernels, or promote `pool` and `coarse` to
   `f64` for `*_f64` kernels.
2. **Sigma grid & stencils.** Pack `grid` (29 floats/cell), `fsGrid` (24 floats/column), and `wSig`
   using the exact same helpers as `hullwave_grad` (`pack_grid_cells_td_*` / `pack_fs_cells_td_*`
   in `crates/lam-hullwave`, or `pack_hwg_grid_cells` / `pack_hwg_fs_cells` in
   `scripts/gen_lam_hullwave_grad.py`). No Kelvin matrix inversion is needed.
3. **Calm-water buoyancy & mass check.** Run `hw_grad_td_evolve_f64` with `steps = 1`, `dofMask = 0`,
   `uFrame = 0`, `waveScale = 0`. `outputs.meanForce.z` is cut-cell buoyancy `Fz0`; set
   `rigidCfg.mass = Fz0 / grav` so the free hull starts in exact vertical equilibrium.
4. **Seakeeping rollout.** Set `dofMask` (e.g., `20` for heave + pitch or `63` for full 6-DOF with
   gentle `omegaMoor`), populate `waves` and initial `u0`, and run `hw_grad_td_evolve_f64` (or
   `hw_grad_td_evolve_f32` on GPU) for `steps` steps with `avgStartStep` skipping the initial
   transient. Use `hw_grad_td_step_*` when you want per-step time histories or surface fields.
5. **Adjoint gradient & optimization.** Call `run_grad` on `hw_grad_td_evolve_f64` (or `_f32`),
   pre-allocating `out_pool` / `out_coarse` in `grad_out` and passing linear objective weights on
   `meanForce`, `meanMotSq`, and `meanAccSq`. Feed the resulting SDF gradient into `step_optimizer`
   or pull it back onto B-spline control points with `hull_cad`.

## Worked example

Reuses the compact `5 x 4 x 5` stretched-sigma tank and `11 x 4 x 5` coarse half-ellipsoid
`SDFBrick` (`L/2 = 1.6 m, B/2 = 0.8 m, T = 1.0 m`, mirrored about `y = 0`) from
`hullwave_grad.guide.md`. The bulk arrays `@data:grid`, `@data:coarse`, and `@data:fsGrid` are
stored in `hullwave_grad_td.guide.data.json` beside this guide and built identically to
`hullwave_grad.guide.md` (`x = -2..2`, `y = -1.5..1.5`, `sig = -1..0`, `h = 2`, `epsScale = 0.5`,
`nu = 3` on `ix = 0, 4`).

- **Calm-water buoyancy.** One fixed-pose step (`dofMask = 0`, `uFrame = 0`, `waveScale = 0`)
  recovers the cut-cell buoyancy `meanForce.z ~ 19991 N` (matching `hullwave_grad`) with zero
  faults.
- **Coupled heave + pitch evolution.** A 2-step `dofMask = 20` rollout at `uFrame = 1.0 m/s` in a
  4 m head wave (`amp = 0.04 m`) produces smooth bounded heave/pitch response and matching
  reverse-mode `run_grad` SDF sensitivities (`out_coarse` nonzero with zero NaNs).

```json lamp-example
[
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 2900}, "save": {"grid": "id"}},
  {"note": "@data:grid: 2900 f64 values (29 per cell, 5x4x5 sigma grid).",
   "tool": "write_buffer", "arguments": {"id": "$grid", "values": "@data:grid"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 480}, "save": {"fs": "id"}},
  {"note": "@data:fsGrid: 480 f64 values (24 per surface node, 5x4 surface grid).",
   "tool": "write_buffer", "arguments": {"id": "$fs", "values": "@data:fsGrid"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 40}, "save": {"u0": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 216}, "save": {"pool": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 6}, "save": {"slots": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$slots", "values": [-1, -1, -1, -1, -1, -1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 546}, "save": {"coarse": "id"}},
  {"note": "@data:coarse: 546 f64 values (padded 13x6x7 coarse SDF of half-ellipsoid).",
   "tool": "write_buffer", "arguments": {"id": "$coarse", "values": "@data:coarse"}},
  {"note": "Single head-sea Airy wave component (amp=0.04 m, lambda=4 m, h=2 m, cosB=-1).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 6}, "save": {"waves": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$waves", "values": [
    0.04, 1.57079632679, 3.91829206, -1, 0, 0.25]}},

  {"note": "Calm-water fixed-pose buoyancy check via hw_grad_td_evolve_f64.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_grad_td", "kernel": "hw_grad_td_evolve_f64",
    "inputs": {
     "grid": "$grid", "fsGrid": "$fs", "u0": "$u0",
     "rigid0": {"cg": {"x": 0, "y": 0, "z": 0},
      "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}},
      "vel": {"x": 0, "y": 0, "z": 0}, "omega": {"x": 0, "y": 0, "z": 0},
      "accEff": {"x": 0, "y": 0, "z": 0}, "alphaBEff": {"x": 0, "y": 0, "z": 0}, "limitHits": 0},
     "t0": 0, "wSig": [8.33333333333, [-16, [12, [-5.33333333333, 1]]]],
     "dims": [5, [4, 5]], "dt": 0.02, "steps": 1, "avgStartStep": 0,
     "phys": {"h": 2, "rho": 1000, "grav": 9.81, "uFrame": 0, "upwind": 0.8,
      "waveScale": 0, "tFade": 0, "pcgMaxIt": 120},
     "pcgTol": 1e-10, "waves": "$waves",
     "rigidCfg": {"mass": 2037.8, "inertiaB": {"x": 600, "y": 1500, "z": 1500},
      "gravity": 9.81, "gammaRelax": 1, "omegaMoor": 0,
      "fTare": {"x": 0, "y": 0, "z": 0}, "mTare": {"x": 0, "y": 0, "z": 0},
      "posLim": {"x": 2, "y": 2, "z": 1}, "cgRef": {"x": 0, "y": 0, "z": 0}, "dofMask": 0},
     "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
     "brickDims": {"nx": 11, "ny": 4, "nz": 5, "blockSize": 4, "bdx": 3, "bdy": 1, "bdz": 2,
      "cnx": 11, "cny": 4, "cnz": 5, "symAxis": 1},
     "brickGeom": {"fineOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "fineSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "coarseOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "coarseSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "symValue": 0},
     "pivot": {"x": 0, "y": 0, "z": 0}, "demiOff": 0}},
   "expect": {"outputs.meanForce.z": {"min": 18400, "max": 26300}, "faultBits": 0}},

  {"note": "2-step heave+pitch rollout with Revolve @grad SDF sensitivity wrt coarse brick.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 546}, "save": {"gCoarse": "id"}},
  {"tool": "run_grad",
   "arguments": {"bundle": "hullwave_grad_td", "kernel": "hw_grad_td_evolve_f64",
    "inputs": {
     "grid": "$grid", "fsGrid": "$fs", "u0": "$u0",
     "rigid0": {"cg": {"x": 0, "y": 0, "z": 0},
      "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}},
      "vel": {"x": 0, "y": 0, "z": 0}, "omega": {"x": 0, "y": 0, "z": 0},
      "accEff": {"x": 0, "y": 0, "z": 0}, "alphaBEff": {"x": 0, "y": 0, "z": 0}, "limitHits": 0},
     "t0": 0, "wSig": [8.33333333333, [-16, [12, [-5.33333333333, 1]]]],
     "dims": [5, [4, 5]], "dt": 0.02, "steps": 2, "avgStartStep": 0,
     "phys": {"h": 2, "rho": 1000, "grav": 9.81, "uFrame": 1.0, "upwind": 0.8,
      "waveScale": 1, "tFade": 0, "pcgMaxIt": 120},
     "pcgTol": 1e-10, "waves": "$waves",
     "rigidCfg": {"mass": 2037.8, "inertiaB": {"x": 600, "y": 1500, "z": 1500},
      "gravity": 9.81, "gammaRelax": 1, "omegaMoor": 0,
      "fTare": {"x": 0, "y": 0, "z": 0}, "mTare": {"x": 0, "y": 0, "z": 0},
      "posLim": {"x": 2, "y": 2, "z": 1}, "cgRef": {"x": 0, "y": 0, "z": 0}, "dofMask": 20},
     "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
     "brickDims": {"nx": 11, "ny": 4, "nz": 5, "blockSize": 4, "bdx": 3, "bdy": 1, "bdz": 2,
      "cnx": 11, "cny": 4, "cnz": 5, "symAxis": 1},
     "brickGeom": {"fineOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "fineSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "coarseOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "coarseSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "symValue": 0},
     "pivot": {"x": 0, "y": 0, "z": 0}, "demiOff": 0},
    "grad_out": {"out_coarse": "$gCoarse"}},
   "expect": {"primalOutputs.meanForce.z": {"min": 18000, "max": 26500}}},
  {"tool": "buffer_stats", "arguments": {"id": "$gCoarse"},
   "expect": {"nonzeroCount": {"min": 1}, "nanCount": 0}}
]
```

## Viewing results

- **Time histories.** Call `hw_grad_td_step_f64` (or `hw_grad_td_step_f32`) in a host loop and plot
  heave `rigid.cg.z`, pitch angle, and `force.x` / `force.z` with `open_view_plot` and
  `append_plot_points`.
- **Free-surface field.** The real part of `u` from `hw_grad_td_step_*` is the wave elevation
  `eta(x, y)` on the `NX x NY` surface grid; extract every even element and view it with
  `open_view_field(dims=[NX, NY, 1])`.
- **Shape sensitivities.** Copy `out_pool` and `out_coarse` from `run_grad` to `f32` buffers and
  colour the hull surface with `sdf_raymarch` in adjoint mode to see where thickening or thinning
  reduces added resistance and wave motions.

## Pitfalls

- **`pcgTol` is always `f64`.** Even for `hw_grad_td_step_f32` and `hw_grad_td_evolve_f32`, pass
  `pcgTol` as a scalar `f64` (recommended `1e-5` to `1e-6` in `f32`, `1e-8` to `1e-10` in `f64`).
- **Inactive DOFs and mass balance.** Always match `rigidCfg.mass` to the calm-water cut-cell
  buoyancy `Fz0 / grav` (or supply `fTare.z`) before unlocking heave (`dofMask & 4`), otherwise a
  buoyancy mismatch launches an initial heave transient.
- **Wave CFL stability.** Keep `dt` small enough that `(uFrame + c_g) * dt / dx_min < 0.6` and
  `upwind` around `0.5` to `1.0` so the explicit RK2 Zakharov free-surface update stays smooth.
- **Revolve checkpoint budget.** `Solver.evolve` uses 12 checkpoint slots; rollouts longer than 12
  steps automatically recompute intermediate checkpoints during `run_grad` without increasing peak
  memory.
- **Frozen added mass across RK2 stages.** Each RK2 Heun step computes the modal added-mass matrix
  `A(t_n)` once on Stage 1 and reuses it on the Stage-2 corrector, halving modal PCG solves per
  step (use smaller `dt` if `dA/dt` is large, e.g., during violent slamming or rapid emergence).
- **Inviscid potential flow.** Viscous skin friction and bilge-keel vortex shedding (especially
  roll damping at resonance) are not modelled; add ITTC-57 friction or Ikeda roll damping
  separately, or validate the final hull in `seakeeping` / `interfoam`.
