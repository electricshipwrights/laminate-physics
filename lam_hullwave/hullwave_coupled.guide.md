---
title: HullWave Coupled Body Motion and Incident Waves
category: Hydrodynamics & Potential Flow
summary: Right-hand sides and added-mass integrals that couple a freely moving hull and incident waves to the hullwave potential solver, so hull accelerations can be solved implicitly.
---

# HullWave Coupled Body Motion and Incident Waves (`hullwave_coupled`)

Adds what a hull that moves freely in six degrees of freedom (6-DOF) in waves needs on top of
`hullwave` (the Laplace solver) and `hullwave_rk4` (free-surface stepping and forces). The
pressure on the hull contains the time derivative of the potential, which depends on the hull's
own acceleration. This bundle splits that derivative as `psi0 + sum_j a_j * psi_j`, where `a_j`
are the six accelerations: each `psi_j` gives one column of the added-mass matrix `A`, and `psi0`
gives the force `F0` the hull would feel with zero acceleration. The accelerations then follow
from the linear system `(M + A) a = F0 + ...`, with the added mass treated implicitly.

The bundle holds right-hand sides and integrals only. Every Laplace problem (`phi`, `psi0`, each
`psi_j`) is solved by `hw1_cutcell_solve_*` of `hullwave` on the same operator. It also supplies
incident waves: a regular wave or a list of wave components that the hull lets through while they
are faded in, and the matching surface targets. For forces on a triangulated hull use
`hullwave_surface`; for gradients use the `hullwave_grad` family.

## Conventions

- **Units and axes.** SI. `z` is up, still water at `z = 0`, depth `h`, bow toward `+x`. Added
  mass is in kg (translation), kg·m (coupling) and kg·m^2 (rotation).
- **Grid and `cutData`.** As in the `hullwave` guide: volume index `(ix*ny + iy)*nz + iz` with
  `iz = nz - 1` the free-surface plane, surface index `ix*ny + iy`, `dims = [nx, [ny, nz]]`.
  `cutData` is the 20-slot-per-node output of `hw1_cutcell_assemble_*`; this bundle reads `dex`
  (slot 8), `act` (9), the hull area vector `hullS` (11-13, pointing into the water), the hull
  point `hullXB` (14-16) and normal `hullNB` (17-19).
- **Precision.** Every kernel has `_f32` and `_f64` twins with the same inputs. The reference time
  stepper runs `_f32` on the Metal GPU; `_f64` is for checks against exact values, as in the
  example. Use one precision for a whole chain.
- **Right-hand sides.** All `*_rhs_*` kernels return `N` values for `hullwave`'s operator (minus
  the Laplacian in flux form). A node in the layer under the surface (`iz = nz - 2`) gets
  `dex * (surface value)`; a hull cut cell gets minus the volume flux its piece of hull pushes
  into the water, `-(velocity . hullS)`. Pass the same `useCross` as to the solve.
- **Modes.** `modeIdx` 0, 1, 2 are unit velocities along `x, y, z`; 3, 4, 5 are unit rotation rates
  about `x, y, z` through `xG`. `omega` is the hull's angular velocity (rad/s) about `xG`.
- **Hull velocity arguments differ between kernels.** The grid moves along `+x` at speed `U`.
  `hw1_cutcell_wave_rhs_*` and `hw1_cutcell_irreg_wave_rhs_*` take `uBody`, the hull velocity in
  earth-fixed axes: `(U + vG.x, vG.y, vG.z)`, with `vG` the velocity of the centre of gravity
  relative to the grid. `hw1_cutcell_psi0_rhs_*` takes `uFrame = U` and `vG` separately, plus
  `uDot = dU/dt`.
- **Regular wave.** `waveAmp` (m), `waveK` (rad/m), `waveOmega` (rad/s), heading `waveBeta` (rad)
  and `wavePhase` (rad). With `kx = waveK * cos(waveBeta)` and `ky = waveK * sin(waveBeta)`, the
  phase at a point is `theta = kx * (x + sFrame) + ky * y - waveOmega * tWave + wavePhase`. The
  elevation is `waveAmp * cos(theta)` and the surface potential is
  `(grav * waveAmp / waveOmega) * sin(theta)`. `waveBeta = 0` travels toward `+x` (following
  seas); `pi` travels toward `-x` (head seas). `sFrame` is the distance the grid has travelled, so
  `x + sFrame` is the earth-fixed position. You supply `waveOmega`; for depth `h` it should
  satisfy `omega^2 = grav * k * tanh(k * h)`. `hDepth` is the depth used in the wave's velocity
  profile (normally `h`).
- **Wave components (`waves`, `HwWaveComp`).** 6 slots per component: `amp`, `k`, `omega`,
  `cos(beta)`, `sin(beta)`, `phase`, with the same meaning as above.
- **`waveFade`.** The fraction of the incident wave's water velocity that the hull lets through:
  1 makes the hull transparent to the wave, 0 makes it solid. The reference driver switches the
  wave on at a chosen time with `waveFade = 1`, lowers it smoothly to 0 over a fade period, and
  keeps the hull's accelerations at zero meanwhile. With `waveFade = 0` or `waveAmp = 0` the wave
  term is skipped.
- **`fsRates`.** 3 slots per surface node, `(dEta/dt, dPhiS/dt, w)`: the output of `hw_fs_rhs_*`
  in `hullwave_rk4`, passed as it is.
- **Results.** `HwWrench` is returned inline as `force` and `moment` (about `xG`), each
  `{x, y, z}`. `hw_irreg_wave_target_*` returns 2 slots per surface node: `eta`, then `phiS`.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `hw1_cutcell_wave_rhs_f64` | step 3 | Right-hand side for `phi`: the surface potential `phiD` under the surface, and in hull cells `-(v . hullS)` with `v = uBody + omega x (hullXB - xG) + waveFade * (wave velocity at hullXB)` for one regular wave. Without a wave it returns the same values as `hw1_cutcell_rhs_*` of `hullwave_rk4`. |
| `hw1_cutcell_wave_rhs_f32` | step 3 | `f32` twin. |
| `hw1_cutcell_irreg_wave_rhs_f64` | step 3 | The same with the wave velocity summed over the components in `waves`. |
| `hw1_cutcell_irreg_wave_rhs_f32` | step 3 | `f32` twin. |
| `hw1_cutcell_modal_rhs_f64` | step 4 | Right-hand side for the modal potential `psi_j` of mode `modeIdx`: in active hull cells `-hullS_k` for a translation or `-((hullXB - xG) x hullS)_k` for a rotation; zero elsewhere, because `psi_j = 0` on the free surface. |
| `hw1_cutcell_modal_rhs_f32` | step 4 | `f32` twin. |
| `hw1_cutcell_modal_wrench_f64` | step 4 | Column `j` of the added-mass matrix from the solved `psi_j`: `force = -rho * sum(psi_j * hullS)` and its moment about `xG`. A cut cell on the top plane uses a quarter of the value one node down. |
| `hw1_cutcell_modal_wrench_f32` | step 4 | `f32` twin. |
| `hw_irreg_wave_target_f64` | step 5 | Elevation and surface potential of the wave components at every surface node and time `tWave`, for the sponge targets `etaT`, `phiT` of `hw_fs_rhs_*`. `dims` is `[nx, ny]`; `fsShape` is a zero `i32` buffer of length `nx*ny`. |
| `hw_irreg_wave_target_f32` | step 5 | `f32` twin. |
| `hw1_cutcell_psi0_rhs_f64` | step 6 | Right-hand side for `psi0`: under the surface, `dex * (dPhiS/dt - w * dEta/dt)` from `fsRates`; in hull cells `-(q . hullS)`, where `q` collects the acceleration terms that do not depend on the unknown accelerations (`uDot` along `x`, the centripetal term, and terms from the hull moving through a non-uniform flow, which need `phi`). With `vG = 0` and `omega = 0` the hull term is `-uDot * hullS.x`. |
| `hw1_cutcell_psi0_rhs_f32` | step 6 | `f32` twin. |

## Pipeline

One stage evaluation of the coupled time stepper: from the current `eta`, `phiS`, hull pose,
`vG`, `omega` and frame speed `U`, get the surface rates and the hull accelerations.

1. `hw_fs_waterplane_fill_*` (`hullwave_rk4`) for a hull that pierces the surface; use the filled
   `eta` and `phiS` from here on.
2. `hw1_cutcell_assemble_*`, the repack into `op` and `mg0`, and four `hw_mg_coarsen_*` calls, as
   in the `hullwave` guide. All solves of this stage reuse them.
3. `hw1_cutcell_wave_rhs_*` (or `hw1_cutcell_irreg_wave_rhs_*`) with `phiD` = filled `phiS`, then
   `hw1_cutcell_solve_*` gives `phi`.
4. For each mode `j` that is free or prescribed: `hw1_cutcell_modal_rhs_*`, solve for `psi_j`
   (start from the previous stage's `psi_j`), `hw1_cutcell_modal_wrench_*`. Entry `A[i][j]` is
   component `i` of `(force.x, force.y, force.z, moment.x, moment.y, moment.z)`.
5. `hw_fs_rhs_*` (`hullwave_rk4`) gives `fsRates`. With incident waves, its sponge targets `etaT`
   and `phiT` are the wave's elevation and surface potential at the stage time: the two fields of
   `hw_irreg_wave_target_*` (for a regular wave, pass a list of one component).
6. `hw1_cutcell_psi0_rhs_*`, then solve for `psi0`.
7. `hw1_cutcell_forces_*` (`hullwave_rk4`) with `dPhiDt = psi0`, `uFrame = U` and
   `uBody = (U + vG.x, vG.y, vG.z)` gives `F0` (`force`, `moment`).
8. On the host, solve `(M + A) a = F0 + gravity + external forces - b` for the accelerations `a`
   of the free modes, where `M` holds the mass and the inertia about `xG` and
   `b = (mass * uDot, 0, 0, omega x (I omega))`. The fluid force on the hull is `F0 - A a`. For a
   hull released in heave only, `a_z = (F0.z - mass * grav) / (mass + A[2][2])`.
9. Advance `eta`, `phiS` and the body state with Runge-Kutta as in the `hullwave_rk4` guide.

The reference driver (`scripts/validate_hullwave_coupled.py`) defaults to `tol = 2e-7`,
`maxIt = 30` and `useCross = 1` for all solves. It does three things in host code that no shipped
kernel does:

- The repack of step 2. The `hullwave` guide has a helper kernel for it.
- Splitting interleaved outputs such as the wave target. The `hw_take_field` helper in the
  `hullwave_rk4` guide does it (`stride = 2` for the wave target).
- Before step 7, setting the top-plane entries of `psi0`. The solver leaves them at 0, and
  `hw1_cutcell_forces_*` reads them in cut cells on the top plane, which exist when the hull
  pierces the surface. The driver sets each to `0.75 * psi0D + 0.25 * psi0(one node down)`, or to
  `psi0D` where the node below is inactive, with `psi0D = dPhiS/dt - w * dEta/dt`.

Through MCP, do the third with this helper, compiled once with
`compile_lay(bundle='hwtop', source=...)` (compiled and run in Lam Studio in both precisions;
replace `F64` by `F32` for the `f32` chain). `fsShape` is a zero `i32` buffer of length `nx*ny`,
and `cut` is the assemble output:

```
package guide.hwtop

kernel def hw_psi0_dir_f64[NF3, NF](fsRates: Buf[F64, NF3], fsShape: Buf[I32, NF]): Buf[F64, NF] = {
  View.map(0 until NF, fsShape) { (i, s) => fsRates(i * 3 + 1) - fsRates(i * 3 + 2) * fsRates(i * 3) }.toBuf
}

kernel def hw_psi0_top_f64[N, N20, NF](psi0: Buf[F64, N], cut: Buf[F64, N20], psi0Dir: Buf[F64, NF], nz: I32): Buf[F64, N] = {
  val a: F64 = 0.75
  val b: F64 = 0.25
  View.map(0 until N, psi0) { (i, v) =>
    val col = i / nz
    if (i - col * nz == nz - 1) {
      val d = psi0Dir(col)
      if (cut((i - 1) * 20 + 9) > 0.5) { a * d + b * psi0(i - 1) } else { d }
    } else { v }
  }.toBuf
}
```

`hw_psi0_dir` returns `psi0D` per surface node; `hw_psi0_top` returns `psi0` with its top plane
filled in.

## Worked example

The piston tank of the `hullwave` and `hullwave_rk4` guides: a tank 2 m by 2 m and 1 m deep with a
flat surface, and a horizontal plate that fills the tank below `z = -0.5` and moves up at
`W = 0.4` m/s. On the 2 x 2 x 5 grid each column owns 1 m^2 of plate. The three Laplace problems
have exact solutions that vary with `z` only:

- `phi = W * z`: the water above the plate moves up with it. The right-hand side is `-W * 1 m^2`
  in each plate cell (mean `-0.08` over 20 nodes); `phi` is `-0.2` on the plate and `-0.1` one
  node up.
- Heave mode: `psi_3 = z`, so `-0.5` on the plate. The added mass is
  `-rho * psi_3 * area = 1000 * 0.5 * 4 = 2000` kg: the mass of the water column above the plate,
  which has to accelerate with it.
- `psi0`: the surface rises at `W`, so the rates are `dEta/dt = w = 0.4` and
  `dPhiS/dt = w^2 / 2 = 0.08`, and the surface value is `0.08 - 0.4 * 0.4 = -0.08`. The flow is
  uniform and the plate does not rotate, so the hull term is zero and `psi0 = -W^2 / 2 = -0.08`
  everywhere.
- Force: with `dPhiDt = psi0` the pressure terms `psi0 + W^2 / 2` cancel. A column moving at
  constant speed carries hydrostatic pressure only, so the force on the plate is minus the weight
  of the water above it: `-1000 * 9.81 * 0.5 * 4 = -19620` N.
- Wave: amplitude 0.1 m, `k = 1` rad/m, so `omega = sqrt(9.81 * tanh(1)) = 2.73336` rad/s. At
  `t = 0` the crest is at `x = 0`. The vertical water velocity at the plate depth is
  `(grav * a * k / omega) * sinh(0.5) / cosh(1) * sin(k x) = 0.12120 * sin(x)`: zero at `x = 0`
  and `0.11021` m/s at `x = 2`. A transparent plate (`waveFade = 1`) lets that through, so the
  cells at `x = 2` get `-0.11021`; with `waveFade = 0.5`, half. The targets at `x = 2` are
  `eta = 0.1 * cos(2) = -0.041615` and `phiS = (9.81 * 0.1 / 2.73336) * sin(2) = 0.32635`.

```json lamp-example
[
  {"note": "Grid: 2 x 2 x 5 nodes, x and y from 0 to 2 m, depth h = 1 m, flat surface (eta = 0).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 2}, "save": {"x": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$x", "values": [0, 2]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 2}, "save": {"y": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$y", "values": [0, 2]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 5}, "save": {"sig": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$sig", "values": [-1, -0.75, -0.5, -0.25, 0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 4}, "save": {"eta": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 20}, "save": {"gridShape": "id"}},

  {"note": "Hull brick with no fine blocks: a slab from z = -2.5 to z = -0.5 (48 padded coarse values of -1), as in the hullwave guide.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 1}, "save": {"pool": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1}, "save": {"slots": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$slots", "values": [-1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 48}, "save": {"coarse": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$coarse", "values": [
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]}},
  {"note": "Stage step 2: assemble (output pre-allocated as flat f64, 20 per node), then op and mg0 and four coarsenings.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 400}, "save": {"cut": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave", "kernel": "hw1_cutcell_assemble_f64",
                 "inputs": {"x": "$x", "y": "$y", "sig": "$sig", "eta": "$eta", "gridShape": "$gridShape",
                            "h": 1.0, "dims": [2, [2, 5]],
                            "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
                            "brickDims": {"nx": 1, "ny": 1, "nz": 1, "blockSize": 8, "bdx": 1, "bdy": 1, "bdz": 1,
                                          "cnx": 2, "cny": 2, "cnz": 1, "symAxis": -1},
                            "brickGeom": {"fineOrigin": {"x": -10, "y": -10, "z": -1.5}, "fineSpacing": {"x": 1, "y": 1, "z": 1},
                                          "coarseOrigin": {"x": -10, "y": -10, "z": -1.5}, "coarseSpacing": {"x": 20, "y": 20, "z": 1},
                                          "symValue": 0.0},
                            "pose": {"cg": {"x": 0, "y": 0, "z": 0}, "pivot": {"x": 0, "y": 0, "z": 0}, "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}}, "demihullOffset": 0.0}},
                 "out": {"out": "$cut"}},
   "expect": {"faultBits": 0}},
  {"note": "op: slots 0-9 of each node of cutData, one node per line.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 200}, "save": {"op": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$op", "values": [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 0.0625, 0, 0.0625, 0, 4, 0, 0, 0, 1,
    0, 0.125, 0, 0.125, 4, 0, 0, 0, 4, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 0.0625, 0.0625, 0, 0, 4, 0, 0, 0, 1,
    0, 0.125, 0.125, 0, 4, 0, 0, 0, 4, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
    0.0625, 0, 0, 0.0625, 0, 4, 0, 0, 0, 1,
    0.125, 0, 0, 0.125, 4, 0, 0, 0, 4, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
    0.0625, 0, 0.0625, 0, 0, 4, 0, 0, 0, 1,
    0.125, 0, 0.125, 0, 4, 0, 0, 0, 4, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 0]}},
  {"note": "mg0: slots 0-5, then 0, then slots 8 and 9 of each node.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 180}, "save": {"mg0": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$mg0", "values": [
    0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 0.0625, 0, 0.0625, 0, 4, 0, 0, 1,
    0, 0.125, 0, 0.125, 4, 0, 0, 4, 1,
    0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 0.0625, 0.0625, 0, 0, 4, 0, 0, 1,
    0, 0.125, 0.125, 0, 4, 0, 0, 4, 1,
    0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 1, 0,
    0.0625, 0, 0, 0.0625, 0, 4, 0, 0, 1,
    0.125, 0, 0, 0.125, 4, 0, 0, 4, 1,
    0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 1, 0,
    0.0625, 0, 0.0625, 0, 0, 4, 0, 0, 1,
    0.125, 0, 0.125, 0, 4, 0, 0, 4, 1,
    0, 0, 0, 0, 0, 0, 0, 1, 0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 3}, "save": {"shape1": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave", "kernel": "hw_mg_coarsen_f64",
                 "inputs": {"fine": "$mg0", "coarseShape": "$shape1", "fineDims": [2, [2, 5]]}},
   "save": {"mg1": "outputs.out"}, "expect": {"faultBits": 0}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 2}, "save": {"shape2": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave", "kernel": "hw_mg_coarsen_f64",
                 "inputs": {"fine": "$mg1", "coarseShape": "$shape2", "fineDims": [1, [1, 3]]}},
   "save": {"mg2": "outputs.out"}, "expect": {"faultBits": 0}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1}, "save": {"shape3": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave", "kernel": "hw_mg_coarsen_f64",
                 "inputs": {"fine": "$mg2", "coarseShape": "$shape3", "fineDims": [1, [1, 2]]}},
   "save": {"mg3": "outputs.out"}, "expect": {"faultBits": 0}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1}, "save": {"shape4": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave", "kernel": "hw_mg_coarsen_f64",
                 "inputs": {"fine": "$mg3", "coarseShape": "$shape4", "fineDims": [1, [1, 1]]}},
   "save": {"mg4": "outputs.out"}, "expect": {"faultBits": 0}},
  {"note": "Zero buffers: the solver's starting guess and the surface potential phiS.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 20}, "save": {"x0": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 4}, "save": {"phiS": "id"}},

  {"note": "Stage step 3: velocity potential. Plate moving up at 0.4 m/s, no wave.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_coupled", "kernel": "hw1_cutcell_wave_rhs_f64",
                 "inputs": {"cutData": "$cut", "phiD": "$phiS",
                            "uBody": {"x": 0, "y": 0, "z": 0.4}, "omega": {"x": 0, "y": 0, "z": 0}, "xG": {"x": 1.0, "y": 1.0, "z": -0.5},
                            "waveAmp": 0.0, "waveK": 1.0, "waveOmega": 2.73336, "waveBeta": 0.0, "wavePhase": 0.0,
                            "waveFade": 0.0, "tWave": 0.0, "sFrame": 0.0, "hDepth": 1.0, "grav": 9.81,
                            "dims": [2, [2, 5]], "useCross": 0}},
   "save": {"rhsPhi": "outputs.out"}, "expect": {"faultBits": 0}},
  {"note": "-0.4 m^3/s in each of the 4 plate cells.",
   "tool": "buffer_stats", "arguments": {"id": "$rhsPhi"},
   "expect": {"mean": {"approx": -0.08, "rel": 1e-9}, "nonzeroCount": 4}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave", "kernel": "hw1_cutcell_solve_f64",
                 "inputs": {"op": "$op", "mg1": "$mg1", "mg2": "$mg2", "mg3": "$mg3", "mg4": "$mg4",
                            "rhs": "$rhsPhi", "x0": "$x0", "dims": [2, [2, 5]], "useCross": 0, "tol": 1e-10, "maxIt": 30}},
   "save": {"phi": "outputs.out"}, "expect": {"faultBits": 0}},
  {"note": "First column, bottom to top: phi = 0.4 * z on the plate and above it; 0 inside the plate and on the top plane.",
   "tool": "read_buffer", "arguments": {"id": "$phi", "element_offset": 0, "count": 5},
   "expect": {"values.1": 0, "values.2": {"approx": -0.2, "rel": 1e-8}, "values.3": {"approx": -0.1, "rel": 1e-8}, "values.4": 0}},

  {"note": "Stage step 4: heave mode (modeIdx 2). rhs = -hullS.z = -1 in the plate cells.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_coupled", "kernel": "hw1_cutcell_modal_rhs_f64",
                 "inputs": {"cutData": "$cut", "xG": {"x": 1.0, "y": 1.0, "z": -0.5}, "modeIdx": 2}},
   "save": {"rhsPsi": "outputs.out"}, "expect": {"faultBits": 0}},
  {"tool": "buffer_stats", "arguments": {"id": "$rhsPsi"},
   "expect": {"min": {"approx": -1.0, "rel": 1e-9}, "mean": {"approx": -0.2, "rel": 1e-9}, "nonzeroCount": 4}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave", "kernel": "hw1_cutcell_solve_f64",
                 "inputs": {"op": "$op", "mg1": "$mg1", "mg2": "$mg2", "mg3": "$mg3", "mg4": "$mg4",
                            "rhs": "$rhsPsi", "x0": "$x0", "dims": [2, [2, 5]], "useCross": 0, "tol": 1e-10, "maxIt": 30}},
   "save": {"psi3": "outputs.out"}, "expect": {"faultBits": 0}},
  {"note": "psi_3 = z: -0.5 on the plate, -0.25 one node up.",
   "tool": "read_buffer", "arguments": {"id": "$psi3", "element_offset": 0, "count": 5},
   "expect": {"values.2": {"approx": -0.5, "rel": 1e-8}, "values.3": {"approx": -0.25, "rel": 1e-8}, "values.4": 0}},
  {"note": "Heave column of the added-mass matrix: A33 = 2000 kg, no coupling to surge or pitch.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_coupled", "kernel": "hw1_cutcell_modal_wrench_f64",
                 "inputs": {"psiJ": "$psi3", "cutData": "$cut", "rho": 1000.0, "xG": {"x": 1.0, "y": 1.0, "z": -0.5}, "dims": [2, [2, 5]]}},
   "expect": {"faultBits": 0,
              "outputs.out.force.z": {"approx": 2000.0, "rel": 1e-8},
              "outputs.out.force.x": {"approx": 0.0, "abs": 1e-6},
              "outputs.out.moment.y": {"approx": 0.0, "abs": 1e-6}}},

  {"note": "Stage steps 5-6: surface rates (dEta/dt, dPhiS/dt, w) = (0.4, 0.08, 0.4) at each of the 4 surface nodes, written by hand in place of hw_fs_rhs.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 12}, "save": {"fsRates": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$fsRates", "values": [0.4, 0.08, 0.4,  0.4, 0.08, 0.4,  0.4, 0.08, 0.4,  0.4, 0.08, 0.4]}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave_coupled", "kernel": "hw1_cutcell_psi0_rhs_f64",
                 "inputs": {"phi": "$phi", "cutData": "$cut", "fsRates": "$fsRates", "phiS": "$phiS", "eta": "$eta",
                            "x": "$x", "y": "$y", "sig": "$sig", "h": 1.0, "uFrame": 0.0, "uDot": 0.0,
                            "vG": {"x": 0, "y": 0, "z": 0.4}, "omega": {"x": 0, "y": 0, "z": 0}, "xG": {"x": 1.0, "y": 1.0, "z": -0.5},
                            "dims": [2, [2, 5]], "useCross": 0}},
   "save": {"rhsPsi0": "outputs.out"}, "expect": {"faultBits": 0}},
  {"note": "No hull term on the plate; under the surface, dex * (0.08 - 0.4 * 0.4) = 4 * (-0.08).",
   "tool": "read_buffer", "arguments": {"id": "$rhsPsi0", "element_offset": 0, "count": 5},
   "expect": {"values.2": {"approx": 0.0, "abs": 1e-9}, "values.3": {"approx": -0.32, "rel": 1e-8}}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave", "kernel": "hw1_cutcell_solve_f64",
                 "inputs": {"op": "$op", "mg1": "$mg1", "mg2": "$mg2", "mg3": "$mg3", "mg4": "$mg4",
                            "rhs": "$rhsPsi0", "x0": "$x0", "dims": [2, [2, 5]], "useCross": 0, "tol": 1e-10, "maxIt": 30}},
   "save": {"psi0": "outputs.out"}, "expect": {"faultBits": 0}},
  {"note": "psi0 = -W^2 / 2 throughout the water.",
   "tool": "read_buffer", "arguments": {"id": "$psi0", "element_offset": 0, "count": 5},
   "expect": {"values.2": {"approx": -0.08, "rel": 1e-8}, "values.3": {"approx": -0.08, "rel": 1e-8}}},

  {"note": "Stage step 7: force with dPhiDt = psi0. The pressure is hydrostatic: minus the weight of the water above the plate.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_rk4", "kernel": "hw1_cutcell_forces_f64",
                 "inputs": {"phi": "$phi", "dPhiDt": "$psi0", "cutData": "$cut", "phiS": "$phiS", "eta": "$eta",
                            "x": "$x", "y": "$y", "sig": "$sig", "h": 1.0, "rho": 1000.0, "grav": 9.81,
                            "uFrame": 0.0, "uBody": {"x": 0, "y": 0, "z": 0.4}, "omega": {"x": 0, "y": 0, "z": 0}, "xG": {"x": 1.0, "y": 1.0, "z": -0.5},
                            "dims": [2, [2, 5]]}},
   "expect": {"faultBits": 0,
              "outputs.out.force.z": {"approx": -19620.0, "rel": 1e-8},
              "outputs.out.fzHydro": {"approx": -19620.0, "rel": 1e-8},
              "outputs.out.force.x": {"approx": 0.0, "abs": 1e-6}}},

  {"note": "Incident wave, hull at rest and fully transparent (waveFade = 1): amplitude 0.1 m, k = 1 rad/m, omega = sqrt(9.81 * tanh(1)).",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_coupled", "kernel": "hw1_cutcell_wave_rhs_f64",
                 "inputs": {"cutData": "$cut", "phiD": "$phiS",
                            "uBody": {"x": 0, "y": 0, "z": 0}, "omega": {"x": 0, "y": 0, "z": 0}, "xG": {"x": 1.0, "y": 1.0, "z": -0.5},
                            "waveAmp": 0.1, "waveK": 1.0, "waveOmega": 2.73336, "waveBeta": 0.0, "wavePhase": 0.0,
                            "waveFade": 1.0, "tWave": 0.0, "sFrame": 0.0, "hDepth": 1.0, "grav": 9.81,
                            "dims": [2, [2, 5]], "useCross": 0}},
   "save": {"rhsWave": "outputs.out"}, "expect": {"faultBits": 0}},
  {"note": "Column at x = 0 (under the crest): no vertical flow through the plate.",
   "tool": "read_buffer", "arguments": {"id": "$rhsWave", "element_offset": 0, "count": 5},
   "expect": {"values.2": {"approx": 0.0, "abs": 1e-9}}},
  {"note": "Column at x = 2: the wave moves up through the 1 m^2 plate cell at 0.11021 m/s.",
   "tool": "read_buffer", "arguments": {"id": "$rhsWave", "element_offset": 10, "count": 5},
   "expect": {"values.2": {"approx": -0.110206, "rel": 1e-4}, "values.3": 0}},

  {"note": "The same wave as a one-component list (amp, k, omega, cos beta, sin beta, phase); target output is 2 f64 per surface node.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 6}, "save": {"waves": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$waves", "values": [0.1, 1.0, 2.73336, 1.0, 0.0, 0.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 4}, "save": {"fsShape": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 8}, "save": {"target": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave_coupled", "kernel": "hw_irreg_wave_target_f64",
                 "inputs": {"x": "$x", "y": "$y", "fsShape": "$fsShape", "waves": "$waves",
                            "tWave": 0.0, "sFrame": 0.0, "grav": 9.81, "dims": [2, 2]},
                 "out": {"out": "$target"}},
   "expect": {"faultBits": 0}},
  {"note": "(eta, phiS) at surface node 0 (x = 0) and node 2 (x = 2).",
   "tool": "read_buffer", "arguments": {"id": "$target"},
   "expect": {"values.0": {"approx": 0.1, "rel": 1e-9}, "values.1": {"approx": 0.0, "abs": 1e-12},
              "values.4": {"approx": -0.0416147, "rel": 1e-5}, "values.5": {"approx": 0.326346, "rel": 1e-4}}},
  {"note": "Irregular-wave right-hand side with the hull half transparent: half of the regular-wave value.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_coupled", "kernel": "hw1_cutcell_irreg_wave_rhs_f64",
                 "inputs": {"cutData": "$cut", "phiD": "$phiS", "waves": "$waves",
                            "uBody": {"x": 0, "y": 0, "z": 0}, "omega": {"x": 0, "y": 0, "z": 0}, "xG": {"x": 1.0, "y": 1.0, "z": -0.5},
                            "waveFade": 0.5, "tWave": 0.0, "sFrame": 0.0, "hDepth": 1.0, "grav": 9.81,
                            "dims": [2, [2, 5]], "useCross": 0}},
   "save": {"rhsIrreg": "outputs.out"}, "expect": {"faultBits": 0}},
  {"tool": "read_buffer", "arguments": {"id": "$rhsIrreg", "element_offset": 10, "count": 5},
   "expect": {"values.2": {"approx": -0.055103, "rel": 1e-4}}}
]
```

The example runs all six `_f64` kernels of this bundle, with `hw1_cutcell_assemble_f64`,
`hw_mg_coarsen_f64` and `hw1_cutcell_solve_f64` from `hullwave` and `hw1_cutcell_forces_f64` from
`hullwave_rk4`. `op` and `mg0` are written as literal numbers because a worked example cannot call
`compile_lay`; they are the repack of the assemble output. It does not run stage steps 1, 5, 8 and
9: the plate does not pierce the surface, the surface rates are written by hand, and the wave
calls only check right-hand sides and targets (no solve with a wave). The `_f32` twins are not
run.

## Viewing results

- A right-hand side or a solved potential:
  `open_view_field(buffer=<psi>, dims=[nx, ny, nz], layout='xyz', mode='slice2d', axis='y')`.
  `layout='xyz'` matches the index order used here.
- Wave targets: split the 2-slot output into `eta` and `phiS` first, then
  `open_view_field(buffer=<eta>, dims=[nx, ny], layout='xyz')`.
- Added mass: the six `hw1_cutcell_modal_wrench_*` results are the columns of `A`; print them as
  a table. Plot motion histories with `open_view_plot(series=[...])`.

## Pitfalls

- **`uBody` here includes the frame speed; `vG` does not.** For a hull held in a grid moving at
  `U`, pass `uBody = (U, 0, 0)` to the wave right-hand sides and `uFrame = U`, `vG = 0` to
  `hw1_cutcell_psi0_rhs_*`. In `hullwave_surface`, `uBody` excludes the frame speed.
- **Zeros on the top plane are not results.** `hw1_cutcell_solve_*` returns 0 there. That is
  correct for `psi_j`. For `psi0`, fill the top plane before `hw1_cutcell_forces_*` if the hull
  pierces the surface (see Pipeline). The kernels in this bundle read surface values from `phiD`,
  `phiS` and `fsRates`, never from the top plane of `phi`.
- **`waveOmega` is not checked.** The kernels use the `waveOmega` you pass; a value that does not
  match `waveK` and the depth gives a wave that is not a solution, and `waveOmega = 0` with the
  wave switched on returned values near `1e11` with `faultBits = 0`.
- **`hw_irreg_wave_target_*` takes `dims = [nx, ny]`.** Passing `[nx, [ny, nz]]` is rejected with
  `Expected integer value`. Its output is a struct buffer: pre-allocate `2 * nx * ny` floats and
  pass them through `out`, or `read_buffer` refuses it.
- **Round-off in right-hand sides.** Cells where the hull term cancels can hold values near
  `1e-15` instead of 0, so `nonzeroCount` from `buffer_stats` can overcount. Check values.
- **`A` is the instantaneous added mass.** `psi_j = 0` on the free surface, so `A` is the
  high-frequency limit and has no wave-making part. Waves made by the hull's motion enter through
  `phi` and `psi0` as the surface evolves.
- **Stale operator and potentials.** `cutData`, `op` and the multigrid levels change with `eta`
  and pose, so every stage redoes step 2, and all `psi_j` must be solved again before their
  columns are used.
- **Resolution.** Forces and added mass are sums over cut cells and inherit the grid's accuracy.
  The reference test (a submerged sphere, six cells per radius) accepts a heave added mass between
  0.90 and 1.05 times the exact `0.5 * rho * V`.
- **Non-converged solves.** `faultBits = 16` from `hw1_cutcell_solve_*` means `maxIt` ran out; the
  kernels here do not iterate.
