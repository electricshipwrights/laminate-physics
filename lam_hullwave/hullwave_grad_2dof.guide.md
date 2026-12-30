---
title: Differentiable Hull Wave Drag with Free Sinkage and Trim
category: Adjoint Optimization (@grad)
summary: Steady wave drag of an SDF-brick hull floating freely at a given mass: waves, sinkage and trim are solved together in one kernel, with gradients. Use it to compare or optimize hulls at equal displacement.
---

# Differentiable Hull Wave Drag with Free Sinkage and Trim (`hullwave_grad_2dof`)

Computes the steady inviscid or transom+friction drag of a hull that moves at constant speed through
calm water while free to rise, sink and pitch. The two `@grad` objective kernels
(`hw_grad_steady_2dof_wave_drag_f64` and `hw_grad_steady_2dof_transom_drag_f64`) iterate the wave
pattern together with the sinkage and trim at which the water carries the hull's weight with no
pitch moment, and return `J = Rx + wZ*sinkage + wTh*trim`. A third forward kernel,
`hw_steady_2dof_fields_f64`, runs the same coupled 2-DOF steady solve and returns
`((uFilled, phi3D), Vec3(Rx, sinkage, trim))` — waterplane-filled `(eta, phiS/uFrame)`, 3D velocity
potential `phi3D`, drag, sinkage, and trim — for wave visualization and multi-fidelity VOF
warm-starting. The hull is a two-level SDF brick cut into a fixed sigma grid, exactly as in
`hullwave_grad`. In Lam Studio the `@grad` steady gradient is incomplete at present (see Pitfalls);
the forward results, wave fields, sinkage, and trim are not affected.

The underlying wave model is nonlinear potential flow (no flow separation or breaking waves; heave
and pitch only, with no roll, sway or yaw): `hw_grad_steady_2dof_wave_drag_f64` and
`hw_steady_2dof_fields_f64` compute inviscid wave drag only, while
`hw_grad_steady_2dof_transom_drag_f64` adds ITTC-78 `(1+k)` skin friction and smooth wet-to-dry
transom base drag. Choosing between the three related bundles:

- `hullwave_grad`: attitude fixed. Buoyancy checks, quick drag numbers, cases with known attitude.
- `hullwave_grad_2dof` (this one): the hull floats freely at a given mass. Use it whenever two
  hull shapes are compared, because a shape change then shows up as a change of sinkage and trim
  at equal displacement, not as a lighter or heavier boat.
- `hullwave_grad_foiling`: the same free-floating hull with a lifting hydrofoil attached.

## Conventions

Every input that also exists in `hw_grad_steady_wave_drag_f64` of `hullwave_grad` has the same
meaning and layout here.

- **Frame and units.** SI units, all values `f64`. `+x` to the bow, `+y` to port, `z` up, still
  water at `z = 0`, flat bottom at `z = -h`. The hull moves toward `+x` at `uFrame` m/s.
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
- **`u0`.** Starting wave state, 2 `f64` per surface node: `(eta, phiS / uFrame)`. A zero buffer of
  length `2*NF` is the normal start. `xShape` is any `f64` buffer of length `NX`; it is not used.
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
- **`pose` is the reference attitude.** `{cg, pivot, quat: {wx: {re: w, im: x}, yz: {re: y, im: z}},
  demihullOffset}`: the hull point `pivot` sits at world point `cg`, turned by `quat`. Pass the
  hull as baked (normally `quat` with `w = 1`). The kernel applies the solved sinkage and trim on
  top of it and does not return the changed pose.
- **`pose.cg` is the centre of gravity.** The weight acts there and the pitch moment is taken about
  it, so `cg.x` is the longitudinal and `cg.z` the vertical position of the centre of gravity. To
  place the centre of gravity without moving the hull, set `pivot` equal to `cg`.
- **Equilibrium.** The kernel finds sinkage `s` (m) and trim `theta` (rad) with `Fz = mass * grav`
  and `My = 0`. `Fz` is the vertical force of the water (positive up) and `My` its moment about
  `pose.cg` (positive bow-down). `mass` is the mass of the whole boat in kg, also when the brick
  stores only half the hull.
- **Sinkage and trim signs.** Sinkage is added to `cg.z`: negative means the hull sits lower than
  drawn (the usual squat at speed). Trim is a rotation about the `y` axis through `pose.cg`,
  positive bow-down. The same attitude as a pose for other kernels is `cg.z + s` and
  `quat = (w, x, y, z) = (cos(theta/2), 0, sin(theta/2), 0)`.
- **Objective.** `J = Rx + wZ*s + wTh*theta`, with drag `Rx` in newtons, `wZ` in N/m and `wTh` in
  N/rad. With both weights zero, `J` is the drag at equilibrium.
- **`transomCfg` and `viscCfg`** (`hw_grad_steady_2dof_transom_drag_f64` only). Two `Vec3[F64]`
  inputs `{x, y, z}` adding $C^1$-differentiable wet-to-dry transom ventilation, wet-transom
  recirculating base suction, and ITTC-1957 $(1+k)$ friction to `Rx`:
  - `transomCfg = {x: x_tr, y: eps_x, z: c_base}`: body-frame longitudinal transom threshold
    `x_tr` (m, cells aft of `x_tr` with body-frame cut-cell area normal `n_x < -0.60`, smoothed
    over `eps_x` m in `x` and `0.15` in `n_x`, are classified as stern transom) and separated
    wet-transom base-suction coefficient `c_base` (dimensionless, typically `0.14`; Hoerner 1965 /
    Doctors 2003). Effective transom immersion `T_eff = 2 * M_tr / A_tr` and transom Froude number
    `Fr_T = |uFrame| / sqrt(g * T_eff)` drive a $C^1$ Doctors ventilation fraction `f_dry(Fr_T)`
    across `Fr_T in [1.5, 2.5]` that blends longitudinal transom-face pressure between wet
    separated base suction `0.5 * rho * uFrame^2 * c_base * (1 - f_dry)` and dry ventilated
    atmospheric release (`p = 0`), while subtracting `w_tr * f_dry * A_x` from wetted area. Pass
    `c_base = 0` and `x_tr` far aft of the stern (e.g. `-100`) to disable transom modifications.
  - `viscCfg = {x: k_form, y: L_ref, z: nu_e6}`: ITTC-1978 form factor `1 + k` (`k_form`, pass `0`
    for inviscid-only drag), reference hull waterline length `L_ref` (m), and kinematic viscosity
    in `10^-6 m^2/s` (`nu_e6`, e.g. `1.004` for fresh water at 20 °C or `1.19` for seawater at
    15 °C). Adds `k_form * C_F(Re) * 0.5 * rho * uFrame^2 * S_wet` to `Rx` (where `S_wet` is the
    cut-cell submerged hull area).
- **`aWp`, `iL`.** Waterplane area (m^2) and its longitudinal second moment (m^4). They only scale
  the attitude updates: the converged result is the same for values from half to four times the
  true ones, so estimates are enough. Both must be positive.
- **`att0`.** Starting attitude `{re: s, im: theta * sqrt(iL / aWp)}`. Zeros are the normal start.
- **Solver controls.** `pcgTol`, `pcgMaxIt` for each Laplace solve (`1e-9`, 20000 on production
  grids); `convTol` (an RMS residual in metres) and `convMaxIt` for the coupled iteration
  (`1e-8`, 80); `betaMix` 0.5 to 0.7; `upwind` 1.0.
- **Results.** `run_kernel` returns `J` as `outputs.out`; `run_grad` returns it as
  `primalOutputs.out_0` with gradients in `gradOutputs`, keyed `out_<input>`. `out_wZ` is the
  sinkage and `out_wTh` the trim.
- **`faultBits`.** 0 is a clean run. 16 means the iteration did not converge and the number is
  not usable.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `hw_grad_steady_2dof_wave_drag_f64` | free sinkage and trim, inviscid `@grad` | Solves the steady free surface, sinkage and trim together at speed `uFrame` for a boat of mass `mass`, and returns `J = Rx + wZ*sinkage + wTh*trim`. Takes every input of `hw_grad_steady_wave_drag_f64` except `wFz` and `wMy`, plus `att0`, `mass`, `aWp`, `iL`, `wZ`, `wTh`. |
| `hw_grad_steady_2dof_transom_drag_f64` | free sinkage and trim, wet-to-dry transom + ITTC-78 friction, `@grad` | Same coupled 2-DOF steady solve and IFT adjoint as `hw_grad_steady_2dof_wave_drag_f64`, plus `transomCfg` ($C^1$ Doctors `Fr_T` ventilation & wet-transom base suction `c_base`) and `viscCfg` (`(1+k) C_F(Re)` skin friction on dynamic wetted area). |
| `hw_steady_2dof_fields_f64` | free sinkage and trim fields (forward) | Runs the same coupled 2-DOF steady solve in one call and returns `((uFilled, phi3D), Vec3(Rx, sinkage, trim))` — waterplane-filled `(eta, phiS/uFrame)`, converged 3D velocity potential `phi`, drag, sinkage, and trim for wave visualization and multi-fidelity VOF warm-starting. |

## Pipeline

1. **Inputs.** Bake the hull brick with `sdf_mesh_bake` or `hull_cad` and copy `pool` and `coarse`
   into `f64` buffers. Build `grid`, `fsGrid`, `wSig` and the Kelvin tables from the layouts above.
   No kernel builds them, and `vy`, `vyInv`, `nuM` and `kInv` must be computed outside Lam Studio:
   write small tables with `write_buffer`, load large ones from `.npy` files with `load_file`.
   These are the same buffers `hullwave_grad` takes.
2. **Mass.** Use the boat's displacement. To float the hull at the waterline it was drawn at, take
   the buoyancy the grid actually resolves: run `hw_grad_laplace_drag_f64` of `hullwave_grad` at
   rest (`uFrame = 0`, zero `eta3D` and `phiS3D`, `wFz = 1`) and set `mass = result / grav`. On a
   coarse grid this differs from `rho * volume`, and using the exact volume would sink the hull to
   make up the difference.
3. **`aWp`, `iL`, centre of gravity.** Take them from `hydrostatics` or from the main dimensions.
   Put the centre of gravity in `pose.cg` (and `pose.pivot`).
4. **Solve.** Run the kernel with `wZ = wTh = 0`. Require `faultBits = 0`. The result is the drag.
5. **Sinkage and trim.** Either run again with `wZ = 1` and with `wTh = 1` and subtract the first
   result, or call `run_grad` once and read `out_wZ` and `out_wTh`.
6. **Speed sweep.** Rebuild the Kelvin tables for each `uFrame` and repeat steps 4 and 5; several
   speeds can go in one `run_batch`.
7. **Optimize.** The design variables are the brick values `coarse` and `pool`. Each iteration:
   `run_grad` for `J` and the gradients (pre-allocate `out_coarse` and `out_pool` and pass them
   in `grad_out`), then `step_optimizer(param_buffer=<coarse>, grad_buffer=<its gradient>,
   method='adam', lr=..., id=...)`, and the same for `pool` with its own `id`. `lr` is a distance
   in metres (millimetres in practice), and `min_buffer`/`max_buffer` set to the starting brick
   minus and plus an allowed offset keep the shape close to the original. The mass stays fixed, so
   the comparison is at equal displacement throughout. The reference optimization of a 2 m hull
   (4 steps on two smooth shape modes, offsets within 25 mm) lowered the drag from 0.912 N to
   0.645 N.

Step 7 does not work in Lam Studio at present: see the first pitfall.

## Worked example

The half-ellipsoid hull of the `hullwave_grad` example (half-length 1.6 m, half-beam 0.8 m, draft
1.0 m) in a tank 4 m x 3 m x 2 m deep on a 5 x 4 x 5 grid, at 1.7 m/s (Froude number 0.30). The
grid is far too coarse for accurate numbers.

Arrays written as `"@data:<name>"` are bulk numbers that are not shipped with the plugin. They are
in `hullwave_grad_2dof.guide.data.json`, beside this guide in the laminate-physics repository.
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

The checks are relations that hold regardless of resolution:

- **Mass.** The resolved buoyancy at rest is 19990.79 N, so `mass = 19990.79 / 9.81 = 2037.797` kg
  floats the hull at its drawn waterline. `aWp = pi * 1.6 * 0.8` and `iL = pi * 1.6^3 * 0.8 / 4`.
- **Drag** at equilibrium is positive (110.75 N), and `faultBits` is 0.
- **Sinkage and trim.** `J` is linear in `wZ`, so the run with `wZ = 1000` N/m must return
  `110.7545 + 1000 * s`, and `out_wZ` from `run_grad` must be the same `s`: -12.4 mm. The hull
  squats, as displacement hulls do at this speed. `out_wTh` is the trim, -0.0093 rad (bow up).
- **Force balance.** Putting that attitude into the fixed-attitude kernel of `hullwave_grad`
  (`cg.z = -0.0124336`, `quat = (cos(theta/2), 0, sin(theta/2), 0)`) with `wFz = 1`, `wMy = 1`
  returns drag + `Fz` + `My`. At equilibrium `Fz` is the weight, `2037.797 * 9.81 = 19990.79` N,
  and `My` is 0, so the result is `110.75 + 19990.79 = 20101.54`. With the trim sign reversed it
  would be off by 143.
- **More mass.** Loading the boat 5% heavier must sink it further by about
  `0.05 * volume / waterplane area = 0.05 * (2/3) * 1.0 = 33` mm, to about -46 mm. The run gives
  -44.8 mm.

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

  {"note": "Buoyancy of the hull as baked, at rest (bundle hullwave_grad). mass = 19990.79 / 9.81 = 2037.797 kg.",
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
     "pose": {"cg": {"x": 0, "y": 0, "z": 0}, "pivot": {"x": 0, "y": 0, "z": 0},
      "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}}, "demihullOffset": 0},
     "h": 2, "rho": 1000, "grav": 9.81, "uFrame": 0, "dims": [5, [4, 5]], "pcgTol": 1e-11,
     "pcgMaxIt": 400, "wFz": 1, "wMy": 0}},
   "expect": {"outputs.out": {"approx": 19990.79, "rel": 1e-06}}},
  {"note": "Drag at the free sinkage and trim equilibrium, in newtons.", "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_grad_2dof", "kernel": "hw_grad_steady_2dof_wave_drag_f64",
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
     "pcgTol": 1e-11, "pcgMaxIt": 400, "convTol": 1e-10, "convMaxIt": 150,
     "att0": {"re": 0, "im": 0}, "mass": 2037.797054, "aWp": 4.021239, "iL": 2.573593, "wZ": 0,
     "wTh": 0}},
   "expect": {"outputs.out": {"min": 10}, "faultBits": 0}},
  {"note": "wZ = 1000 N/m adds 1000 * sinkage: 110.7545 - 12.4336.", "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_grad_2dof", "kernel": "hw_grad_steady_2dof_wave_drag_f64",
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
     "pcgTol": 1e-11, "pcgMaxIt": 400, "convTol": 1e-10, "convMaxIt": 150,
     "att0": {"re": 0, "im": 0}, "mass": 2037.797054, "aWp": 4.021239, "iL": 2.573593, "wZ": 1000,
     "wTh": 0}},
   "expect": {"outputs.out": {"approx": 98.3209, "rel": 0.0001}}},
  {"note": "out_wZ is the sinkage in metres and out_wTh the trim in radians. Other gradients: see Pitfalls.",
   "tool": "run_grad",
   "arguments": {"bundle": "hullwave_grad_2dof", "kernel": "hw_grad_steady_2dof_wave_drag_f64",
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
     "pcgTol": 1e-11, "pcgMaxIt": 400, "convTol": 1e-10, "convMaxIt": 150,
     "att0": {"re": 0, "im": 0}, "mass": 2037.797054, "aWp": 4.021239, "iL": 2.573593, "wZ": 0,
     "wTh": 0}},
   "expect": {"primalOutputs.out_0": {"approx": 110.7545, "rel": 1e-05},
    "gradOutputs.out_wZ": {"approx": -0.0124336, "rel": 0.001},
    "gradOutputs.out_wTh": {"approx": -0.009347, "rel": 0.001}}},
  {"note": "Fixed-attitude kernel at that sinkage and trim: drag + Fz + My = 110.75 + weight 19990.79 + 0.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_grad", "kernel": "hw_grad_steady_wave_drag_f64",
    "inputs": {
     "grid": "$grid", "fsGrid": "$fs", "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
     "brickDims": {"nx": 11, "ny": 4, "nz": 5, "blockSize": 4, "bdx": 3, "bdy": 1, "bdz": 2,
      "cnx": 11, "cny": 4, "cnz": 5, "symAxis": 1},
     "brickGeom": {"fineOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "fineSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "coarseOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "coarseSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "symValue": 0},
     "pose": {"cg": {"x": 0, "y": 0, "z": -0.0124336}, "pivot": {"x": 0, "y": 0, "z": 0},
      "quat": {"wx": {"re": 0.99998908, "im": 0}, "yz": {"re": -0.0046735, "im": 0}},
      "demihullOffset": 0},
     "u0": "$u0", "xShape": "$xShape", "wSig": [8.33333333333, [-16, [12, [-5.33333333333, 1]]]],
     "aMat": "$aMat", "kInv": "$kInv", "vy": "$vy", "vyInv": "$vyInv", "nuM": "$nuM", "h": 2,
     "rho": 1000, "grav": 9.81, "uFrame": 1.7, "upwind": 1, "betaMix": 0.5, "dims": [5, [4, 5]],
     "pcgTol": 1e-11, "pcgMaxIt": 400, "convTol": 1e-10, "convMaxIt": 150, "wFz": 1, "wMy": 1}},
   "expect": {"outputs.out": {"approx": 20101.544, "rel": 1e-05}, "faultBits": 0}},
  {"note": "5% more mass: the hull sinks about 0.05 * V / Awp = 33 mm further.", "tool": "run_grad",
   "arguments": {"bundle": "hullwave_grad_2dof", "kernel": "hw_grad_steady_2dof_wave_drag_f64",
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
     "pcgTol": 1e-11, "pcgMaxIt": 400, "convTol": 1e-10, "convMaxIt": 150,
     "att0": {"re": 0, "im": 0}, "mass": 2139.686907, "aWp": 4.021239, "iL": 2.573593, "wZ": 0,
     "wTh": 0}},
   "expect": {"gradOutputs.out_wZ": {"approx": -0.0458, "rel": 0.1}}}
]
```

## Viewing results

- The `@grad` objective kernels return one scalar `J`. For a resistance curve, plot `J`, sinkage and
  trim against speed with `open_view_plot`; during an optimization add a point per step with
  `append_plot_points`.
- To see the hull at its floating attitude, copy `pool` and `coarse` to `f32` buffers and render
  them with `sdf_raymarch`, using the pose `cg.z + s`, `quat = (cos(theta/2), 0, sin(theta/2), 0)`.
- For the converged wave elevation, 3D velocity potential, and `(Rx, sinkage, trim)` in a single call,
  run `hw_steady_2dof_fields_f64`. Extract the `eta` entries (every even index of `uFilled`) to view
  with `open_view_field(..., dims=[NX, NY], layout='xyz', mode='heightfield3d')`, or inspect `phi3D`
  with `dims=[NX, NY, NZ]`.

## Pitfalls

- **Gradients are incomplete in Lam Studio.** `run_grad` runs on the Metal backend, where the
  backward pass of this kernel stops early: it returns `faultBits = 17` and zeros for `out_pool`,
  `out_coarse`, `out_pose`, `out_mass` and the other inputs. Only `primalOutputs.out_0`, `out_wZ`
  and `out_wTh` are right. Do not feed the zero gradients to an optimizer. The same kernel
  compiled for the C99 backend returns full gradients, so this is a backend fault. Until it is
  fixed, differentiate in Lam Studio by finite differences of `run_kernel` over a few shape
  parameters.
- **Mass the hull cannot carry.** With three times the resolved displacement the kernel returns
  `faultBits = 16` and a meaningless number. A boat much lighter than the brick converges with a
  large positive sinkage: check `out_wZ` against the draft.
- **Centre of gravity far from the centre of buoyancy** gives a large trim. On the example grid,
  moving `cg.x` 40 mm aft trims the hull 0.11 rad bow-up. If the trim surprises you, check `cg.x`
  and whether `pivot` was moved with it.
- **`f32` brick, wrong `dims` order.** Neither is detected. An `f32` `pool` or `coarse` is read as
  garbage, and `dims` other than `[NX, [NY, NZ]]` scrambles the grid, both with a plausible-looking
  result.
- **Resolution.** Sinkage, trim and drag all depend on the grid. Compare designs on the same grid
  with the same `upwind` and `epsF`. The reference runs use 32 cells per hull length and 10 sigma
  layers, and agree with the forward solver within 0.15 mm of sinkage and 0.035 degrees of trim.
- **Inviscid vs total drag.** `hw_grad_steady_2dof_wave_drag_f64` returns inviscid wave drag only; use `hw_grad_steady_2dof_transom_drag_f64` with `transomCfg` and `viscCfg` when optimizing transom-stern hulls or total resistance `(1+k) R_F + R_W + R_tr`.
