---
title: Differentiable Hull Wave Drag at Fixed Attitude
category: Adjoint Optimization (@grad)
summary: Steady potential-flow wave drag, vertical force and pitch moment of an SDF-brick hull held at fixed sinkage and trim, as one scalar objective with gradients for hull shape and pose.
---

# Differentiable Hull Wave Drag at Fixed Attitude (`hullwave_grad`)

Computes the steady inviscid force on a hull that moves at constant speed through calm water and
returns it as one number, `J = Rx + wFz*Fz + wMy*My`: wave-making drag `Rx`, vertical force `Fz`
and pitch moment `My`. The hull is a two-level SDF brick cut into a fixed sigma grid (a grid whose
layers stretch between the flat bottom and the moving free surface), so nothing is meshed. The two
objective kernels (`hw_grad_laplace_drag_f64` and `hw_grad_steady_wave_drag_f64`) are `@grad`:
`run_grad` returns the derivative of `J` with respect to every input, including every SDF value of
the hull and its pose. A third forward kernel, `hw_steady_wave_fields_f64`, runs the same steady
solve and returns the converged wave-surface/potential fields `((uFilled, phi3D), Vec3(Rx, Fz, My))`
for visualization and multi-fidelity VOF warm-starting. In Lam Studio the gradient is complete only
for the Laplace kernel at present (see Pitfalls).

The model is nonlinear potential flow: no friction, no separation, no breaking waves. The hull is
held at the sinkage and trim you give it. Choosing between the three related bundles:

- `hullwave_grad` (this one): attitude fixed. Use it for buoyancy checks, for a quick drag number,
  and when sinkage and trim are known or do not matter.
- `hullwave_grad_2dof`: the hull floats freely. Give it a mass and it finds sinkage and trim. Use
  it to compare hull shapes at equal displacement.
- `hullwave_grad_foiling`: the free-floating hull with a lifting hydrofoil attached.

For time stepping, motion in waves or wave fields to look at, use `hullwave_rk4`. For viscous flow
use `interfoam`.

## Conventions

- **Frame and units.** SI units (m, s, kg, N), all values `f64`. `+x` points to the bow, `+y` to
  port, `z` up. Still water is `z = 0` and the flat bottom is `z = -h`. The grid travels with the
  hull at `uFrame` m/s toward `+x`, so water passes toward `-x` and the wake trails toward `-x`.
- **Objective.** `Rx` is drag in newtons, positive when it opposes the motion. `Fz` is the total
  vertical force of the water on the hull (buoyancy plus the dynamic part), positive up. `My` is
  the moment about the `y` axis through `pose.cg`, positive bow-down: an upward force ahead of
  `pose.cg` gives a negative `My`. `wFz` is dimensionless and `wMy` is in 1/m. With `wFz = wMy = 0`
  the output is the drag alone.
- **Volume grid.** `NX * NY * NZ = N` nodes at `x[ix]`, `y[iy]` and sigma levels `sig[iz]`, all
  increasing, with `sig[0] = -1` (bottom) and `sig[NZ-1] = 0` (free surface). A node sits at height
  `z = -h + (sig + 1) * (eta + h)`, where `eta` is the wave height of its column. Cell index is
  `(ix*NY + iy)*NZ + iz`. `NZ` must be at least 5. The input `dims` is `[NX, [NY, NZ]]`; it goes in
  `inputs`, and no tool-level `dims` argument is needed.
- **`grid` buffer.** 29 `f64` per cell: `alloc_buffer('f64', 29*N)`. Each group of three is ordered
  `x`, `y`, sigma. In order:
  - 0-2 `pos`: `x[ix], y[iy], sig[iz]`.
  - 3-5 `wCell`: width of the node's control volume along each axis. Its faces lie halfway to the
    neighbours; at the first and last node the face is the node itself (a half cell).
  - 6-8 `dFace`: spacing to the previous node along each axis (at the first node, to the next).
  - 9-11 `dPlus`: spacing to the next node (at the last node, to the previous).
  - 12-14 `dSpan`: `x[ix+1] - x[ix-1]` and likewise for `y`, sigma (at an end node, the one
    available spacing).
  - 15-16 `sMid`: sigma of the lower and upper control-volume face.
  - 17-19 `bMask`: 1 if `iz = NZ-1`; 1 if `iz = NZ-2`; 1 if `0 < ix < NX-1`. Otherwise 0.
  - 20-22 `eMask`: 1 if `ix > 0`; 1 if `ix < NX-1`; 1 if `iy > 0`.
  - 23-25 `fMask`: 1 if `iy < NY-1`; 1 if `iz > 0`; 1 if `iz < NZ-1`.
  - 26-28 `epsF`: `epsScale * (wCell.x, wCell.y, wCell.sigma * h)` in metres. The hull surface is
    blurred over this half-width when cell faces are cut. `epsScale` is a number you choose: the
    reference runs use 0.25 on production grids and 0.35 to 0.65 on very coarse ones.
- **`fsGrid` buffer** (steady kernels). One entry per surface node, `NF = NX * NY`, index
  `ix*NY + iy`, 24 `f64` each:
  - 0-1 `x, y`. 2 `sW = sqrt(wCell.x * wCell.y)`. 3 `nu`, the sponge rate in 1/s (see below).
  - 4-8 `d1X`: weights of `d/dx` at `x[ix]` on the nodes `ix-2 .. ix+2`: the five-point
    finite-difference weights for those node positions, `(1, -8, 0, 8, -1) / (12*d)` for uniform
    spacing `d`.
  - 9-13 `d4X`: weights of the fourth difference used for dissipation, `(1, -4, 6, -4, 1) / (12*d)`
    with `d` the mean of the two adjacent spacings (the one spacing at an end node).
  - 14-18 `d1Y`, 19-23 `d4Y`: the same along `y`.
  - Walls. A neighbour outside the grid is replaced by its mirror image in the wall: node `-k` by
    node `k`, taken at position `2*x[0] - x[k]`, and node `NX-1+k` by node `NX-1-k`, taken at
    `2*x[NX-1] - x[NX-1-k]`. Compute the five weights with those positions, then add each mirrored
    weight to the slot of the node it mirrors. On a uniform grid the first node gets `d1X = 0` and
    `d4X = (0, 0, 6, -8, 2) / (12*d)`.
- **Sponge.** `nu` is zero in the interior and rises toward the open ends of the tank to absorb
  outgoing waves. The reference grids use `nu = 4 * (1 - dist/width)^3` within `width` of a
  boundary (`dist` is the distance to it): 1.2 m at both `x` ends and 0.6 m at both `y` sides for a
  2 m hull.
- **`eta3D`, `phiS3D`** (Laplace kernel only). `N` values each: the wave height (m) and the surface
  potential (m^2/s) of the cell's column, repeated in all `NZ` cells of the column. Zero buffers
  mean a flat surface.
- **`u0`** (steady kernel). Starting wave state, 2 `f64` per surface node: `(eta, phiS / uFrame)`.
  A zero buffer of length `2*NF` is the normal start. `xShape` is any `f64` buffer of length `NX`;
  it is not used.
- **`wSig`.** Five weights of `d/dsig` at the surface over `sig[NZ-1], sig[NZ-2], .., sig[NZ-5]`
  (one-sided finite-difference weights for those levels), as nested pairs
  `[w0, [w1, [w2, [w3, w4]]]]`. For uniform spacing `d` they are `(25/12, -4, 3, -4/3, 1/4) / d`.
- **Kelvin tables** `aMat`, `kInv`, `vy`, `vyInv`, `nuM` (steady kernels). They precondition the
  free-surface iteration with the linear wave equations of the empty tank. They depend on the
  grid, `h`, `uFrame`, `upwind`, `grav` and the sponge, not on the hull. The converged answer does
  not depend on them (on the example grid, tables built for 1.2 m/s give the same drag at
  1.7 m/s), but badly matched tables can keep the iteration from converging. `vy`, `vyInv`, `nuM`
  and `kInv` need an eigen-decomposition and matrix inverses, which no kernel or tool provides:
  compute them outside Lam Studio (the reference builder uses numpy). With `Wx[ix] = wCell.x` and
  `Wy[iy] = wCell.y`:
  - `aMat`, `NX*NX` values, entry `ix*NX + jx`: `A = uFrame*D1 - upwind*|uFrame|*D4 - diag(nuX)`.
    `D1` and `D4` are the `d1X` and `d4X` weights as `NX x NX` matrices (slot `k` of row `ix` is
    column `ix - 2 + k`). `nuX[ix]` is the smallest `nu` in row `ix`.
  - Modes of an axis with nodes `a[0..n-1]` and widths `W`: let `S` be the symmetric matrix with
    `S[i][i+1] = S[i+1][i] = 1 / (a[i+1] - a[i])` and each diagonal entry minus the sum of the
    other entries of its row. Decompose `W^-1/2 S W^-1/2 = Q diag(lam) Q^T` (symmetric
    eigen-decomposition, `lam <= 0`). Then `V[i][m] = Q[i][m] / sqrt(W[i])` and
    `Vinv[m][i] = Q[i][m] * sqrt(W[i])`. Do this for `y` (`lamY`, `Vy`, `VyInv`) and for `x`
    (`lamX`, `Vx`, `VxInv`). The sign of each eigenvector is free.
  - `vy`, `NY*NY` values, entry `iy*NY + m`: `Vy[iy][m]`. `vyInv`, entry `m*NY + iy`:
    `VyInv[m][iy]`.
  - `nuM`, `NY` values: `nuM[m] = sum over iy of Wy[iy] * nuY[iy] * Vy[iy][m]^2`, with `nuY[iy]`
    the smallest `nu` in column `iy`.
  - `kInv`, `NY*NX*NX` values, entry `(m*NX + ix)*NX + jx`: for each `y` mode `m`, the inverse of
    `(A - nuM[m]*I)^2 / grav + Vx diag(kap) VxInv`, where `kap[q] = kappa(lamX[q] + lamY[m])`.
  - `kappa(lam)` is the vertical velocity at the surface per unit surface potential of a mode
    with eigenvalue `lam`, in still water. Set `p[NZ-1] = 1` and solve for `p[0 .. NZ-2]`: at each
    of those levels, with `dm = dFace.sigma`, `dp = dPlus.sigma` and `w = wCell.sigma` of the level,
    `(p[iz] - p[iz-1]) / (h*dm) + (p[iz] - p[iz+1]) / (h*dp) = lam*h*w*p[iz]` (leave out the first
    term at `iz = 0`). Then `kappa = (w0*p[NZ-1] + w1*p[NZ-2] + .. + w4*p[NZ-5]) / h` with the
    `wSig` weights. It approaches `k * tanh(k*h)` with `k = sqrt(-lam)` as the sigma grid is
    refined; on the example grid, tables built with that closed form converge to the same drag.
- **Hull brick** `pool`, `slots`, `coarse`, `brickDims`, `brickGeom`. The two-level SDF brick
  format of the `sdf_mesh_bake` guide, but `pool` and `coarse` must be `f64` here. Values are
  signed distance in metres, negative inside the hull.
  - `brickDims`: `nx, ny, nz` fine node counts; `blockSize`; `bdx, bdy, bdz` block counts
    (`ceil(n / blockSize)`); `cnx, cny, cnz` coarse node counts; `symAxis` (1 means only the
    `y >= symValue` half is stored and mirrored; any value other than 0, 1, 2 means no mirror).
  - `brickGeom`: `fineOrigin`, `fineSpacing`, `coarseOrigin`, `coarseSpacing` (metres, hull
    coordinates) and `symValue`.
  - `coarse`: `(cnx+2)*(cny+2)*(cnz+2)` values, index `(i*(cny+2) + j)*(cnz+2) + k`, with node
    `(ix, iy, iz)` stored at `(ix+1, iy+1, iz+1)`. The outer ghost layer continues the field
    linearly (`2*v[0] - v[1]`), except below node 0 on the mirror axis, where it copies node 1.
    Pad one axis after another, so that edges and corners are filled too.
  - `slots`: `bdx*bdy*bdz` `i32`, index `(bx*bdy + by)*bdz + bz`: the pool slot of a fine block,
    or `-1` to use the coarse level there. `pool`: `(blockSize+2)^3` values per stored block.
- **`pose`.** `{cg, pivot, quat: {wx: {re: w, im: x}, yz: {re: y, im: z}}, demihullOffset}`. A world
  point `p` is looked up in the brick at `pivot + R^T (p - cg)`: the hull point `pivot` sits at
  world point `cg`, turned by the unit quaternion `quat`. With `cg = pivot = 0` and `w = 1` the
  brick coordinates are world coordinates. Raising `cg.z` lifts the hull. `demihullOffset` is 0
  for a monohull.
- **Solver controls.** `pcgTol`, `pcgMaxIt`: tolerance and iteration cap of the Laplace solve
  (`1e-9`, 20000 on production grids). `convTol`, `convMaxIt`: tolerance (an RMS surface residual
  in metres) and cap of the free-surface iteration (`1e-8`, 80). `betaMix`: step factor of that
  iteration, 0.5 to 0.7; it does not change the converged answer. `upwind`: strength of the
  fourth-difference dissipation, 1.0 in all reference runs; it does change the answer.
- **Results.** `run_kernel` returns `J` as `outputs.out`. `run_grad` returns it as
  `primalOutputs.out_0` and the gradients in `gradOutputs`, keyed `out_<input>` with the layout of
  that input: `out_pool` and `out_coarse` in N per metre of SDF value, `out_pose.cg` in N/m,
  `out_wFz` (equal to `Fz`) and `out_wMy` (equal to `My`).
- **`faultBits`.** 0 is a clean run. 16 means an iteration hit its cap before its tolerance, and
  the returned number is not converged. 8 means an out-of-range read, usually a buffer of the wrong
  type or length.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `hw_grad_laplace_drag_f64` | fixed free surface, `@grad` | One Laplace solve for the flow under a free surface that you prescribe (`eta3D`, `phiS3D`), then `J`. With zero fields the surface is flat: there are no waves, so drag is near zero and `Fz` is buoyancy plus the dynamic pressure of that flow. Use it to check the brick and pose (`uFrame = 0`, `wFz = 1` gives buoyancy) and as the fast gradient test. |
| `hw_grad_steady_wave_drag_f64` | steady waves, `@grad` | Iterates the free surface to its steady state at speed `uFrame` inside the kernel (accelerated fixed point, one Laplace solve per iteration), then returns `J` at that state. This is the wave-drag kernel. Its gradient uses the implicit-function adjoint, so no iteration history is stored. |
| `hw_steady_wave_fields_f64` | steady wave fields & forces (forward) | Runs the same fixed-attitude Anderson steady solve in one call and returns `((uFilled, phi3D), Vec3(Rx, Fz, My))` — waterplane-filled `(eta, phiS/uFrame)`, 3D velocity potential `phi`, and forces for visualization and multi-fidelity VOF warm-starting. |

## Pipeline

1. **Hull brick.** Bake the hull into `pool`, `slots`, `coarse` with `sdf_mesh_bake` (from a
   triangle mesh) or `hull_cad` (from a spline hull), or load one with `load_sdf_brick`. Those give
   `f32` buffers: copy `pool` and `coarse` into `f64` buffers with `read_buffer` and `write_buffer`.
2. **Grid tables.** Build `grid`, `fsGrid`, `wSig` and the Kelvin tables from the layouts above. No
   kernel builds them. `grid`, `fsGrid`, `wSig` and `aMat` are closed-form. `vy`, `vyInv`, `nuM`
   and `kInv` need an eigen-decomposition and matrix inverses, so they must be computed outside
   Lam Studio. Small tables can be written with `write_buffer` (64 KB per call); for real grids
   save each table as a `.npy` file of `f64` and load it with `load_file`. The tables do not
   depend on the hull, so build them once per grid and speed. The reference builders are
   `pack_hwg_grid_cells`, `pack_hwg_fs_cells` and `build_kelvin_for_shift3d` in
   `scripts/gen_lam_hullwave_grad.py` of the laminate-physics repository (not part of Lam Studio).
3. **Check buoyancy.** Run `hw_grad_laplace_drag_f64` with zero `eta3D` and `phiS3D`,
   `uFrame = 0`, `wFz = 1`, `wMy = 0`. The result is the buoyancy in newtons. Compare it with
   `rho * grav * volume` from `hydrostatics`. A large gap means the grid or the brick is too coarse,
   or the pose is wrong.
4. **Drag.** Run `hw_grad_steady_wave_drag_f64` with `u0` zero and `wFz = wMy = 0`. Require
   `faultBits = 0`. To get `Fz` and `My` as well, run it again with `wFz = 1` and with `wMy = 1`
   and subtract, or read `out_wFz` and `out_wMy` from one `run_grad` call.
5. **Gradient.** Call `run_grad` with the same inputs. Pre-allocate the gradient buffers you want
   to read (`out_coarse`, `out_pool`) and pass them in `grad_out`. Every buffer gradient you do not
   pass is allocated new on each call; dispose of them or they pile up.
6. **Optimize.** The design variables are the brick values (`coarse`, `pool`) or the pose. Each
   iteration: `run_grad` for `J` and the gradient, then
   `step_optimizer(param_buffer=<coarse>, grad_buffer=<its gradient>, method='adam', lr=..., id=...)`
   updates the brick in place; repeat for `pool` with its own `id`. With Adam the first step moves
   every value that has a gradient by exactly `lr`, so `lr` is a distance in metres: use
   millimetres (the example uses 5 mm on a 3.2 m hull). Bound the change with `min_buffer` and
   `max_buffer` set to the starting brick minus and plus an allowed offset (the reference shape
   optimization allows 25 mm on a 2 m hull). In a healthy run `J` moves the right way on every
   step, `gradNorm` changes slowly (11619, then 11731 in the example), `clampedCount` stays 0 until
   the bounds are reached, and the forward `faultBits` is 0. Stepping raw SDF values roughens the
   surface after a few steps. For real shape work move a small number of smooth shape parameters
   instead: with `hull_cad`, `hull_vbs_sdf_pullback_f64` turns the SDF gradient into a gradient on
   spline control points. Changing the shape changes the displacement; repeat step 3 to see by how
   much, or optimize with `hullwave_grad_2dof`.

At present step 5 works in Lam Studio only for `hw_grad_laplace_drag_f64`. See the first pitfall.

## Worked example

A half-ellipsoid hull (half-length 1.6 m, half-beam 0.8 m, draft 1.0 m, deck at `z = 0.5`) in a
tank 4 m long, 3 m wide and 2 m deep, on a very small grid: 5 x 4 x 5 nodes with 1 m cells and
sigma layers of 0.25. The brick has no fine blocks: all geometry is in a coarse level of
11 x 4 x 5 nodes at 0.5 m spacing, mirrored about `y = 0`. The sponge is `nu = 3` 1/s on the two
end rows of nodes. The tables were built for `uFrame = 1.7` m/s (Froude number 0.30).

Arrays written as `"@data:<name>"` are bulk numbers that are not shipped with the plugin. They are
in `hullwave_grad.guide.data.json`, beside this guide in the laminate-physics repository.
Each can be rebuilt from the layouts in Conventions with these inputs:

- `grid`, `fsGrid`: `x = -2, -1, 0, 1, 2`; `y = -1.5, -0.5, 0.5, 1.5`;
  `sig = -1, -0.75, -0.5, -0.25, 0`; `h = 2`; `epsScale = 0.5`; `nu = 3` on the rows `ix = 0` and
  `ix = 4`, 0 elsewhere.
- `aMat`, `kInv`, `vy`, `vyInv`: the Kelvin tables of that grid and sponge for `uFrame = 1.7`,
  `upwind = 1`, `grav = 9.81`, rounded to between 6 and 10 significant digits. `nuM` is zero for
  this sponge.
- `coarse`: the only brick level that holds geometry (no fine blocks; `symAxis = 1` mirrors it
  about `y = 0`). Coarse node `(i, j, k)`, `i < 11`, `j < 4`, `k < 5`, is the hull point
  `(-2.5 + 0.5*i, 0.5*j, -1.5 + 0.5*k)`. Its value is an approximate signed distance to the hull,
  rounded to 1 mm. With `F = (x/1.6)^2 + (y/0.8)^2 + (min(z, 0)/1.0)^2 - 1`, `d1 = F / |grad F|`
  and `d0 = 0.8 * (sqrt(F + 1) - 1)`: `d = d1` where `|d1| < 0.6`, otherwise whichever of `d0` and
  `d1` is larger in size. The value is `max(d, z - 0.5)`, which cuts the hull off at the deck. The
  ghost layer is then added: 13 x 6 x 7 = 546 values.

The grid is far too coarse for accurate forces, so the checks are relations that hold at any
resolution:

- **Buoyancy.** Archimedes gives `rho * g * (2/3) * pi * 1.6 * 0.8 * 1.0 = 26299` N. The coarse
  grid and brick capture 19991 N of it. The same hull shape on finer grids and bricks approaches
  the exact value from below (94%, 98.6% and 99.3% at 6, 13 and 26 cells per hull length), so the
  check is a window below 26299 N.
- **Moment sign.** With `pose.cg` and `pose.pivot` both moved 0.5 m aft the hull stays in place
  and moments are taken about the new point. The buoyancy acts 0.5 m ahead of it, so
  `My = -0.5 * Fz` and the objective with `wFz = 0.5`, `wMy = 1` is zero (to 0.1% of either term).
- **No waves, no drag.** Under a flat free surface a fore-and-aft symmetric hull in potential
  flow has no drag (d'Alembert). The result is -0.2 N. With the free surface solved, the hull
  makes waves and the drag is positive: 112.7 N.
- **Gradient.** For `J = Rx + Fz` at 1.7 m/s, `gradOutputs.out_pose.cg.z` must equal the central
  difference of two `run_kernel` calls with the hull raised and lowered 1 mm:
  `(19938.8423 - 20002.7074) / 0.002 = -31932.5` N/m. It is negative because raising the hull
  loses buoyancy; its size is 81% of `rho * g * waterplane area = 39448` N/m, in line with the
  buoyancy deficit. `out_rho` is `J / rho` because every force is proportional to density.
- **Optimizer step.** Lowering an SDF value moves the surface outward, so the gradient of `J` with
  respect to `coarse` is negative on average. One Adam step with `maximize` and `lr = 0.005` lowers
  every value that has a gradient by 5 mm, which thickens the hull by a 5 mm shell. The wetted
  area is 7.9 m^2, so buoyancy and `J` should rise by about `9810 * 7.9 * 0.005 = 387` N. The run
  gives 411 N; the check allows 30% either way. This step shows the mechanics; maximizing
  buoyancy is not a design goal.

```json lamp-example
[
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 2900}, "save": {"grid": "id"}},
  {"note": "@data:grid: 2900 values, 29 per cell in the `grid` layout, cell index (ix*4 + iy)*5 + iz.",
   "tool": "write_buffer", "arguments": {"id": "$grid", "values": "@data:grid"}},
  {"note": "A zero field of N values: used for both eta3D and phiS3D (flat free surface at rest).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 100}, "save": {"zeroN": "id"}},
  {"note": "Hull brick. No fine blocks: one unused 6x6x6 pool block, every slot -1, all geometry in coarse.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 216}, "save": {"pool": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 6}, "save": {"slots": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$slots", "values": [
    -1, -1, -1, -1, -1, -1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 546}, "save": {"coarse": "id"}},
  {"note": "@data:coarse: 546 values, the padded 13 x 6 x 7 coarse level of signed distances in metres, index (i*6 + j)*7 + k.",
   "tool": "write_buffer", "arguments": {"id": "$coarse", "values": "@data:coarse"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 480}, "save": {"fs": "id"}},
  {"note": "@data:fsGrid: 480 values, 24 per surface node in the `fsGrid` layout, node index ix*4 + iy.",
   "tool": "write_buffer", "arguments": {"id": "$fs", "values": "@data:fsGrid"}},
  {"note": "Starting wave state (eta, phiS/uFrame) per node: zeros.", "tool": "alloc_buffer",
   "arguments": {"dtype": "f64", "length": 40}, "save": {"u0": "id"}},
  {"note": "xShape is not used by the solve; zeros are fine.", "tool": "alloc_buffer",
   "arguments": {"dtype": "f64", "length": 5}, "save": {"xShape": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 25}, "save": {"aMat": "id"}},
  {"note": "Kelvin tables for uFrame = 1.7, computed outside Lam Studio. @data:aMat: 25 values (NX*NX).",
   "tool": "write_buffer", "arguments": {"id": "$aMat", "values": "@data:aMat"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 100}, "save": {"kInv": "id"}},
  {"note": "@data:kInv: 100 values (NY*NX*NX).", "tool": "write_buffer",
   "arguments": {"id": "$kInv", "values": "@data:kInv"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 16}, "save": {"vy": "id"}},
  {"note": "@data:vy: 16 values (NY*NY).", "tool": "write_buffer",
   "arguments": {"id": "$vy", "values": "@data:vy"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 16}, "save": {"vyInv": "id"}},
  {"note": "@data:vyInv: 16 values (NY*NY).", "tool": "write_buffer",
   "arguments": {"id": "$vyInv", "values": "@data:vyInv"}},
  {"note": "nuM (NY values) is zero for this sponge: the zero-initialized buffer is used as is.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 4}, "save": {"nuM": "id"}},

  {"note": "At rest, wFz = 1: the objective is Fz, the buoyancy in newtons.", "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_grad", "kernel": "hw_grad_laplace_drag_f64",
    "inputs": {
     "grid": "$grid", "eta3D": "$zeroN", "phiS3D": "$zeroN", "pool": "$pool", "slots": "$slots",
     "coarse": "$coarse",
     "brickDims": {"nx": 11, "ny": 4, "nz": 5, "blockSize": 4, "bdx": 3, "bdy": 1, "bdz": 2,
      "cnx": 11, "cny": 4, "cnz": 5, "symAxis": 1},
     "brickGeom": {"fineOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "fineSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "coarseOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "coarseSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "symValue": 0},
     "pose": {"cg": {"x": 0, "y": 0, "z": 0}, "pivot": {"x": 0, "y": 0, "z": 0},
      "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}}, "demihullOffset": 0},
     "h": 2, "rho": 1000, "grav": 9.81, "uFrame": 0, "dims": [5, [4, 5]], "pcgTol": 1e-11,
     "pcgMaxIt": 400, "wFz": 1, "wMy": 0}},
   "expect": {"outputs.out": {"min": 18400, "max": 26300}, "faultBits": 0}},
  {"note": "Moments about a point 0.5 m aft of the hull centre: My = -0.5 * Fz, so 0.5*Fz + My = 0.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_grad", "kernel": "hw_grad_laplace_drag_f64",
    "inputs": {
     "grid": "$grid", "eta3D": "$zeroN", "phiS3D": "$zeroN", "pool": "$pool", "slots": "$slots",
     "coarse": "$coarse",
     "brickDims": {"nx": 11, "ny": 4, "nz": 5, "blockSize": 4, "bdx": 3, "bdy": 1, "bdz": 2,
      "cnx": 11, "cny": 4, "cnz": 5, "symAxis": 1},
     "brickGeom": {"fineOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "fineSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "coarseOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "coarseSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "symValue": 0},
     "pose": {"cg": {"x": -0.5, "y": 0, "z": 0}, "pivot": {"x": -0.5, "y": 0, "z": 0},
      "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}}, "demihullOffset": 0},
     "h": 2, "rho": 1000, "grav": 9.81, "uFrame": 0, "dims": [5, [4, 5]], "pcgTol": 1e-11,
     "pcgMaxIt": 400, "wFz": 0.5, "wMy": 1}},
   "expect": {"outputs.out": {"approx": 0, "abs": 20}}},
  {"note": "Moving at 1.7 m/s under a flat free surface: no waves, so no drag.", "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_grad", "kernel": "hw_grad_laplace_drag_f64",
    "inputs": {
     "grid": "$grid", "eta3D": "$zeroN", "phiS3D": "$zeroN", "pool": "$pool", "slots": "$slots",
     "coarse": "$coarse",
     "brickDims": {"nx": 11, "ny": 4, "nz": 5, "blockSize": 4, "bdx": 3, "bdy": 1, "bdz": 2,
      "cnx": 11, "cny": 4, "cnz": 5, "symAxis": 1},
     "brickGeom": {"fineOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "fineSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "coarseOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "coarseSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "symValue": 0},
     "pose": {"cg": {"x": 0, "y": 0, "z": 0}, "pivot": {"x": 0, "y": 0, "z": 0},
      "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}}, "demihullOffset": 0},
     "h": 2, "rho": 1000, "grav": 9.81, "uFrame": 1.7, "dims": [5, [4, 5]], "pcgTol": 1e-11,
     "pcgMaxIt": 400, "wFz": 0, "wMy": 0}},
   "expect": {"outputs.out": {"approx": 0, "abs": 2}}},
  {"note": "Same speed with the free surface solved to steady state: wave drag in newtons.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_grad", "kernel": "hw_grad_steady_wave_drag_f64",
    "inputs": {
     "grid": "$grid", "fsGrid": "$fs", "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
     "brickDims": {"nx": 11, "ny": 4, "nz": 5, "blockSize": 4, "bdx": 3, "bdy": 1, "bdz": 2,
      "cnx": 11, "cny": 4, "cnz": 5, "symAxis": 1},
     "brickGeom": {"fineOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "fineSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "coarseOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "coarseSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "symValue": 0},
     "pose": {"cg": {"x": 0, "y": 0, "z": 0}, "pivot": {"x": 0, "y": 0, "z": 0},
      "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}}, "demihullOffset": 0},
     "u0": "$u0", "xShape": "$xShape", "wSig": [8.33333333333, [-16, [12, [-5.33333333333, 1]]]],
     "aMat": "$aMat", "kInv": "$kInv", "vy": "$vy", "vyInv": "$vyInv", "nuM": "$nuM", "h": 2,
     "rho": 1000, "grav": 9.81, "uFrame": 1.7, "upwind": 1, "betaMix": 0.5, "dims": [5, [4, 5]],
     "pcgTol": 1e-11, "pcgMaxIt": 400, "convTol": 1e-10, "convMaxIt": 150, "wFz": 0, "wMy": 0}},
   "expect": {"outputs.out": {"min": 10}, "faultBits": 0}},

  {"note": "Finite difference in pose.cg.z for J = Rx + Fz: hull raised 1 mm, then lowered 1 mm.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_grad", "kernel": "hw_grad_laplace_drag_f64",
    "inputs": {
     "grid": "$grid", "eta3D": "$zeroN", "phiS3D": "$zeroN", "pool": "$pool", "slots": "$slots",
     "coarse": "$coarse",
     "brickDims": {"nx": 11, "ny": 4, "nz": 5, "blockSize": 4, "bdx": 3, "bdy": 1, "bdz": 2,
      "cnx": 11, "cny": 4, "cnz": 5, "symAxis": 1},
     "brickGeom": {"fineOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "fineSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "coarseOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "coarseSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "symValue": 0},
     "pose": {"cg": {"x": 0, "y": 0, "z": 0.001}, "pivot": {"x": 0, "y": 0, "z": 0},
      "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}}, "demihullOffset": 0},
     "h": 2, "rho": 1000, "grav": 9.81, "uFrame": 1.7, "dims": [5, [4, 5]], "pcgTol": 1e-11,
     "pcgMaxIt": 400, "wFz": 1, "wMy": 0}},
   "expect": {"outputs.out": {"approx": 19938.8423, "rel": 1e-06}}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave_grad", "kernel": "hw_grad_laplace_drag_f64",
    "inputs": {
     "grid": "$grid", "eta3D": "$zeroN", "phiS3D": "$zeroN", "pool": "$pool", "slots": "$slots",
     "coarse": "$coarse",
     "brickDims": {"nx": 11, "ny": 4, "nz": 5, "blockSize": 4, "bdx": 3, "bdy": 1, "bdz": 2,
      "cnx": 11, "cny": 4, "cnz": 5, "symAxis": 1},
     "brickGeom": {"fineOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "fineSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "coarseOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "coarseSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "symValue": 0},
     "pose": {"cg": {"x": 0, "y": 0, "z": -0.001}, "pivot": {"x": 0, "y": 0, "z": 0},
      "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}}, "demihullOffset": 0},
     "h": 2, "rho": 1000, "grav": 9.81, "uFrame": 1.7, "dims": [5, [4, 5]], "pcgTol": 1e-11,
     "pcgMaxIt": 400, "wFz": 1, "wMy": 0}},
   "expect": {"outputs.out": {"approx": 20002.7074, "rel": 1e-06}}},
  {"note": "Gradient of J with respect to the coarse brick values, readable because it is pre-allocated.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 546}, "save": {"gCoarse": "id"}},
  {"note": "Objective and gradient in one call. out_pose.cg.z matches (19938.8423 - 20002.7074) / 0.002.",
   "tool": "run_grad",
   "arguments": {"bundle": "hullwave_grad", "kernel": "hw_grad_laplace_drag_f64",
    "inputs": {
     "grid": "$grid", "eta3D": "$zeroN", "phiS3D": "$zeroN", "pool": "$pool", "slots": "$slots",
     "coarse": "$coarse",
     "brickDims": {"nx": 11, "ny": 4, "nz": 5, "blockSize": 4, "bdx": 3, "bdy": 1, "bdz": 2,
      "cnx": 11, "cny": 4, "cnz": 5, "symAxis": 1},
     "brickGeom": {"fineOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "fineSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "coarseOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "coarseSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "symValue": 0},
     "pose": {"cg": {"x": 0, "y": 0, "z": 0}, "pivot": {"x": 0, "y": 0, "z": 0},
      "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}}, "demihullOffset": 0},
     "h": 2, "rho": 1000, "grav": 9.81, "uFrame": 1.7, "dims": [5, [4, 5]], "pcgTol": 1e-11,
     "pcgMaxIt": 400, "wFz": 1, "wMy": 0},
    "grad_out": {"out_coarse": "$gCoarse"}},
   "expect": {"primalOutputs.out_0": {"approx": 19970.7713, "rel": 1e-06},
    "gradOutputs.out_pose.cg.z": {"approx": -31932.5, "rel": 0.001},
    "gradOutputs.out_rho": {"approx": 19.9707713, "rel": 1e-06}}},
  {"note": "Lowering phi grows the hull, so dJ/dphi is negative on average. Zero entries are far from the surface.",
   "tool": "buffer_stats", "arguments": {"id": "$gCoarse"},
   "expect": {"nonzeroCount": {"min": 1}, "mean": {"max": 0}, "nanCount": 0}},
  {"note": "One Adam step that increases J: every coefficient with a gradient moves by lr = 5 mm.",
   "tool": "step_optimizer",
   "arguments": {"param_buffer": "$coarse", "grad_buffer": "$gCoarse", "method": "adam", "lr": 0.005,
    "maximize": true, "id": "hull"},
   "expect": {"step": 1, "clampedCount": 0}},
  {"note": "The hull grew by a 5 mm shell: J rises by about rho*g*S*lr = 387 N.", "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_grad", "kernel": "hw_grad_laplace_drag_f64",
    "inputs": {
     "grid": "$grid", "eta3D": "$zeroN", "phiS3D": "$zeroN", "pool": "$pool", "slots": "$slots",
     "coarse": "$coarse",
     "brickDims": {"nx": 11, "ny": 4, "nz": 5, "blockSize": 4, "bdx": 3, "bdy": 1, "bdz": 2,
      "cnx": 11, "cny": 4, "cnz": 5, "symAxis": 1},
     "brickGeom": {"fineOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "fineSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "coarseOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "coarseSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "symValue": 0},
     "pose": {"cg": {"x": 0, "y": 0, "z": 0}, "pivot": {"x": 0, "y": 0, "z": 0},
      "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}}, "demihullOffset": 0},
     "h": 2, "rho": 1000, "grav": 9.81, "uFrame": 1.7, "dims": [5, [4, 5]], "pcgTol": 1e-11,
     "pcgMaxIt": 400, "wFz": 1, "wMy": 0}},
   "expect": {"outputs.out": {"min": 20240, "max": 20475}}},
  {"tool": "reset_optimizer", "arguments": {"id": "hull"}, "expect": {"cleared": 1}}
]
```

## Viewing results

- The kernels return scalars. Plot `J` against iteration with `open_view_plot` and add a point per
  step with `append_plot_points`; `set_progress` shows a progress bar during long loops.
- To see the hull, copy `pool` and `coarse` to `f32` buffers and render them with `sdf_raymarch`.
  Its adjoint mode colours the surface by `out_pool` and `out_coarse` (also copied to `f32`), which
  shows where the objective wants the hull thinner or fuller.
- `out_eta3D` and `out_phiS3D` from the Laplace kernel are `N`-value fields in grid order:
  `open_view_field(buffer=..., dims=[NX, NY, NZ], layout='xyz')`.
- The converged wave field and 3D velocity potential `(uFilled, phi3D)` plus `(Rx, Fz, My)` are
  returned directly by `hw_steady_wave_fields_f64`. Extract the `eta` channel (every even index of
  `uFilled`) to view the free surface with `open_view_field(..., dims=[NX, NY], layout='xyz',
  mode='heightfield3d')`, or inspect `phi3D` with `dims=[NX, NY, NZ]`.

## Pitfalls

- **Steady-kernel gradients are incomplete in Lam Studio.** `run_grad` runs on the Metal backend,
  where the backward pass of `hw_grad_steady_wave_drag_f64` stops early: it returns
  `faultBits = 17` and zeros for `out_pool`, `out_coarse` and `out_pose`. Only
  `primalOutputs.out_0`, `out_wFz`, `out_wMy` and `out_rho` were found correct; treat every other
  gradient from that call as invalid and do not feed it to an optimizer. The same kernel compiled
  for the C99 backend returns the full gradient (it matches finite differences), so this is a
  backend fault, not a property of the method. Until it is fixed, differentiate the steady drag in
  Lam Studio by finite differences of `run_kernel` over a few shape or pose parameters.
- **`faultBits = 1` from `run_grad` on the Laplace kernel is expected.** The backward pass raises
  the divide-by-zero flag although the gradient is correct (it matches finite differences in pose
  and in individual SDF values). The forward pass alone reports 0.
- **`f32` brick.** Buffer types are not checked. An `f32` `coarse` or `pool` is read as garbage: the
  call succeeds with a wrong force, sometimes with `faultBits = 8`.
- **`dims` in the wrong order** gives a wrong number with `faultBits = 0`. It is `[NX, [NY, NZ]]`
  and the grid index is `(ix*NY + iy)*NZ + iz`.
- **Not converged.** `faultBits = 16` means `convMaxIt` or `pcgMaxIt` was too small, or the
  iteration diverged. The returned drag is then arbitrary and can be negative. Raise the caps, lower
  `betaMix`, or check that the Kelvin tables were built for this `uFrame`.
- **Resolution.** Forces converge slowly with grid spacing, and on coarse grids they depend on
  where the hull sits inside a cell: on the example grid, shifting the hull 5 cm along `x` at rest
  produces a spurious 88 N of drag. The reference runs use 32 cells per hull length (62.5 mm for a
  2 m hull) and 10 sigma layers. Compare designs on the same grid, and keep `upwind` and
  `epsScale` fixed: both are part of the discretization (on the example grid `upwind` = 0.5, 1
  and 2 gives 121, 113 and 108 N).
- **Hull out of the water** returns exactly 0 with no fault.
- **Inviscid only.** `Rx` is wave drag. Add friction separately (for example an ITTC-57 line on the
  wetted area) before comparing with measured resistance.
