---
title: Differentiable Hull Wave Drag with a Lifting Hydrofoil
category: Adjoint Optimization (@grad)
summary: Free-floating SDF-brick hull plus one vortex-lattice hydrofoil, coupled both ways: total drag at free sinkage and trim, with gradients for hull shape and foil position, angles and size. For hull-and-foil co-design.
---

# Differentiable Hull Wave Drag with a Lifting Hydrofoil (`hullwave_grad_foiling`)

Adds one lifting foil (a hydrofoil under the hull, or a stern foil that recovers energy from the
stern wave) to the hull model of `hullwave_grad` and `hullwave_grad_2dof`. The foil is a vortex
lattice: a thin lifting surface with a straight wake. The coupling goes both ways. The foil sees
the flow and waves of the hull, and its induced velocities enter the hull pressure and the free
surface. The objective is hull wave drag plus the foil's induced drag plus a viscous profile drag
of the foil, either at a fixed attitude or at the free sinkage and trim where hull and foil
together carry the boat's weight. In Lam Studio the gradient is available only for the
fixed-attitude kernel at present (see Pitfalls).

The flow is inviscid apart from the foil's profile-drag formula. There is no stall, cavitation or
ventilation, and the foil is a single wing symmetric about its centre. Choosing between the
related bundles:

- `hullwave_grad`: bare hull, attitude fixed.
- `hullwave_grad_2dof`: bare hull floating freely at a given mass.
- `hullwave_grad_foiling` (this one): hull and foil. The diagnostic kernel
  (`hw_foiling_steady_2dof_diag_f64`) is the only one of the three that returns the detailed
  hull-vs-foil force breakdown alongside the converged wave state (while `hullwave_grad` and
  `hullwave_grad_2dof` also provide forward wave-field kernels returning `(uFilled, phi3D)`).
- A foil or a set of foils without a hull: `hullwave_vlm_grad`.

## Conventions

Hull, grid and solver inputs are those of `hullwave_grad` (0-DOF kernel) and `hullwave_grad_2dof`
(free-floating kernels), with the same names and layouts. Those guides say more about the pose,
`mass`, `aWp`, `iL` and the solver controls.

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
- **`eta3D`, `phiS3D`** (Laplace kernel). `N` values each: the wave height (m) and the surface
  potential (m^2/s) of the cell's column, repeated in all `NZ` cells of the column. Zero buffers
  mean a flat surface.
- **`u0`** (free-floating kernels). Starting wave state, 2 `f64` per surface node:
  `(eta, phiS / uFrame)`. Zeros are the normal start. `xShape` is any `f64` buffer of length `NX`;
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
- **`pose`.** `{cg, pivot, quat: {wx: {re: w, im: x}, yz: {re: y, im: z}}, demihullOffset}`. The hull
  point `pivot` sits at world point `cg`, turned by the unit quaternion `quat`. In the
  free-floating kernels `pose.cg` is the centre of gravity and `mass`, `aWp`, `iL`, `att0` are as
  in `hullwave_grad_2dof`.
- **Foil placement.** The foil is defined in hull coordinates and moves with the hull (pose,
  sinkage and trim). `foilPos` (m) is the quarter-chord point of the centre section. The span
  coordinate `eta` runs from +1 at the port tip to -1 at the starboard tip:
  `y = foilPos.y + halfSpan * eta`. The leading edge points to `+x`.
- **`foilGeom`** `{x: root chord, y: tip chord, z: half-span}` in metres. The chord varies
  linearly from the centre (`root`) to each tip.
- **`foilAngles`** `{x: incidence, y: twist, z: dihedral}`. Incidence (rad) is positive
  leading-edge up, which gives upward lift. Twist (rad) is the extra incidence at the tips,
  growing linearly with `|eta|`. Dihedral is the tip rise as a fraction of the half-span: a
  section at `eta` is raised by `halfSpan * dihedral * |eta|`.
- **`foilSection`** `{re: maximum camber / chord, im: thickness / chord}`. The camber line is a
  parabolic arc; camber `m` adds `2*m` rad of effective incidence. Thickness enters only the
  profile drag.
- **`nuVisc`** is the kinematic viscosity in centistokes (mm^2/s): about 1.0 to 1.2 for water.
  **`wakeLen`** is the length in metres of the straight wake behind the trailing edge, toward `-x`.
- **`foilRef` buffer.** `NB = NC * NS` panels (`NC` chordwise rows, `NS` spanwise strips), 6 `f64`
  each, panel index `ic*NS + is`. Chord fractions run from 0 at the leading edge to 1 at the
  trailing edge. With `ds = 1 / NC`:
  - `s0 = (ic + 0.25) * ds`: the panel's bound vortex.
  - `s1 = (ic + 1.25) * ds`, or `1.0` on the last row: the aft edge of the vortex ring.
  - `sc = (ic + 0.75) * ds`: the collocation point.
  - `ds`.
  - `eta0 = 1 - 2*is/NS`, `eta1 = 1 - 2*(is + 1)/NS`: the port and starboard edge of the strip
    for equal strips. Any strip edges from +1 to -1 work; the reference runs space them by a
    cosine rule, denser toward the tips.
- **`foilTopo` buffer.** One `i32` per panel: `2 * (up + 1) + te`, where `up` is the index of the
  panel directly ahead of it in the same strip (`-1` on the first row) and `te` is 1 on the
  trailing-edge row. With `NC = 1` every entry is 1. With `NC = 2`, `NS = 4` it is
  `0, 0, 0, 0, 3, 5, 7, 9`.
- **`g0`** (free-floating kernels). Starting circulation of each panel divided by `uFrame`, in
  metres. `NB` zeros to start.
- **Objective.** `drag = hull wave drag + foil circulatory drag + foil profile drag`, in newtons.
  - `hw_grad_laplace_foiling_drag_f64`: `J = drag + wFz*Fz + wMy*My`, where `Fz` (up) and `My`
    (about `pose.cg`, positive bow-down) are sums over hull and foil.
  - Free-floating kernels: `J = drag + wZ*sinkage + wTh*trim` at the attitude where
    `Fz_hull + Fz_foil = mass * grav` and `My_hull + My_foil = 0`. Sinkage (m) is added to `cg.z`;
    trim (rad) is positive bow-down.
- **Profile drag.** `0.5 * rho * uFrame^2 * S * cd0` with planform area `S`,
  `cd0 = 2 * cf * (1 + 2*tc + 60*tc^4) + 0.003 * CL^2`, `cf = 0.074 * Re^-0.2`, `Re` on the mean
  chord and `tc` the thickness ratio.
- **Diagnostic outputs.** `out_0`: 8 `f64` = `[J, hull drag, foil circulatory drag, foil profile
  drag, hull Fz, foil Fz, sinkage (m), trim (rad)]`. `out_1`: the converged surface state, 2 `f64`
  per node, same layout as `u0`. `out_2`: the converged attitude `{re, im}` in the form of `att0`.
  `out_3`: the converged circulations, same layout as `g0`.
- **`faultBits`.** 0 is a clean run; 16 means not converged.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `hw_grad_laplace_foiling_drag_f64` | fixed attitude, `@grad` | Hull and foil under a free surface you prescribe (`eta3D`, `phiS3D`), in one pass: foil circulation in the undisturbed stream, one Laplace solve for the hull with the foil's velocities, then the foil again in the hull's flow. Returns `J = drag + wFz*Fz + wMy*My`. Takes the inputs of `hw_grad_laplace_drag_f64` plus the foil inputs. Use it to size and place the foil and to test gradients. |
| `hw_foiling_steady_2dof_diag_f64` | diagnostic | Solves waves, sinkage, trim and foil circulation together and returns the breakdown `out_0`, the converged state `out_1`, `out_2`, `out_3`. Not differentiable. Its outputs warm-start the next run through `u0`, `att0`, `g0`. |
| `hw_grad_steady_2dof_foiling_drag_f64` | free sinkage and trim, `@grad` | The same solve, returning only `J = drag + wZ*sinkage + wTh*trim`. Takes the inputs of `hw_grad_steady_2dof_wave_drag_f64` plus the foil inputs and `g0`. This is the co-design objective. |

## Pipeline

1. **Hull and grid.** Bake the hull brick with `sdf_mesh_bake` or `hull_cad` and copy `pool` and
   `coarse` into `f64` buffers. Build `grid`, `fsGrid`, `wSig` and the Kelvin tables from the
   layouts above. No kernel builds them, and `vy`, `vyInv`, `nuM` and `kInv` must be computed
   outside Lam Studio: write small tables with `write_buffer`, load large ones from `.npy` files
   with `load_file`. Get `mass`, `aWp`, `iL` as for `hullwave_grad_2dof`.
2. **Foil lattice.** Write `foilRef` and `foilTopo` from the rules above. 1 x 4 panels is enough
   to wire things up; the reference co-design runs use 2 x 6 panels. Allocate `g0`.
3. **Foil at fixed attitude.** Run `hw_grad_laplace_foiling_drag_f64` with zero `eta3D`, `phiS3D`.
   The difference between `wFz = 1` and `wFz = 0` is the total `Fz`; subtract the same number
   without incidence (or from `hw_grad_laplace_drag_f64`) for the lift the foil adds.
4. **Equilibrium.** Run `hw_foiling_steady_2dof_diag_f64`. Require `faultBits = 0`. Read `out_0`
   for the breakdown. Feed `out_1`, `out_2`, `out_3` to later runs as `u0`, `att0`, `g0`. To read
   the wave state, pre-allocate an `f64` buffer of length `2*NF` and pass it as `out_1`.
5. **Objective.** `hw_grad_steady_2dof_foiling_drag_f64` with the same inputs returns `out_0[0]`.
6. **Optimize.** Design variables are the foil values (`foilPos`, `foilAngles`, `foilGeom`,
   `foilSection`) and the hull brick (`coarse`, `pool`). `run_grad` returns `out_foilPos`,
   `out_foilAngles`, `out_foilGeom`, `out_foilSection` inline and `out_coarse`, `out_pool` as
   buffers. The foil values are not buffers, so keep them in a small `f64` design buffer: each
   iteration read it, pass the values to `run_grad`, write the returned gradients into a second
   buffer, and call `step_optimizer(param_buffer=<design>, grad_buffer=<gradients>, method='adam',
   lr=..., min=..., max=..., id=...)`. Use one design buffer per unit (angles in rad, lengths in
   m), because `lr` is the size of the first Adam step in that unit (the example uses 0.002 rad).
   The model has no stall, so bound the incidence yourself (the example uses -0.1 to 0.1 rad),
   and bound positions so the foil stays in the water and clear of the hull. In a healthy run `J`
   falls by about `lr * |gradient|` on the first step.

Step 6 works in Lam Studio only with `hw_grad_laplace_foiling_drag_f64` at present: see the first
pitfall. Its objective has no weight balance, so a drag-only objective will remove the foil's
lift. Give lift a value through a negative `wFz`, as the example does.

## Worked example

The half-ellipsoid hull and 5 x 4 x 5 grid of the `hullwave_grad` example at 1.7 m/s, with a
rectangular foil of chord 0.3 m and span 1.2 m (aspect ratio 4, 12% thick, no camber) centred
0.8 m aft of the centre of gravity and 1.5 m below the waterline, at 0.05 rad incidence. The
lattice is 1 x 4 panels. The grid is too coarse for accurate hull forces.

Arrays written as `"@data:<name>"` are bulk numbers that are not shipped with the plugin. They are
in `hullwave_grad_foiling.guide.data.json`, beside this guide in the laminate-physics repository.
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

The checks are:

- **Gradient against a finite difference.** For `J = drag + Fz` (`wFz = 1`) at fixed attitude,
  `out_foilAngles.x` must match the central difference of two runs at 0.04 and 0.06 rad:
  `(20156.9369 - 20112.6287) / 0.02 = 2215.4` N/rad.
- **Lift slope.** Of that, 2105 N/rad is lift and 110 N/rad is drag. Lifting-line theory for an
  aspect-ratio 4 wing gives `0.5 * rho * U^2 * S * 2*pi * AR / (AR + 2) = 2179` N/rad
  (`S = 0.36` m^2), so the gradient must also lie within 5% of `2179 + 110 = 2289`.
- **Optimizer step.** With `wFz = -0.1` each newton of lift is worth 0.1 N of drag. The gradient
  with respect to incidence is `110 - 0.1 * 2105 = -100.4`: more incidence pays. One Adam step
  with `lr = 0.002` moves the incidence from 0.05 to 0.052 rad, and `J` falls by about
  `0.002 * 100.4 = 0.2` N, from -2000.236 to -2000.436.
- **Equilibrium.** `mass = 2037.797` kg is the hull's resolved buoyancy at rest divided by `grav`
  (see the `hullwave_grad_2dof` example). The foil lifts, so the hull carries less than the
  weight of 19990.79 N (`out_0[4]`) and the foil carries the rest (`out_0[5] > 0`; the two add up
  to the weight). The bare hull squats 12.4 mm at this speed; the foil's 176 N raise it by
  `176 / 33400 = 5.3` mm (33400 N/m is the heave stiffness of this hull on this grid), to about
  -7.2 mm. Lift applied aft of the centre of gravity pushes the bow down: trim is positive.
- **Same objective from the `@grad` kernel.** `hw_grad_steady_2dof_foiling_drag_f64`,
  warm-started from the diagnostic outputs, returns `out_0[0]`.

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
  {"note": "Foil lattice: 1 chordwise x 4 spanwise panels, 6 f64 each (s0, s1, sc, ds, eta0, eta1).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 24}, "save": {"foilRef": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$foilRef", "values": [
    0.25, 1, 0.75, 1, 1, 0.5,
    0.25, 1, 0.75, 1, 0.5, 0,
    0.25, 1, 0.75, 1, 0, -0.5,
    0.25, 1, 0.75, 1, -0.5, -1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 4}, "save": {"foilTopo": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$foilTopo", "values": [
    1, 1, 1, 1]}},
  {"note": "Starting circulation per panel: zeros.", "tool": "alloc_buffer",
   "arguments": {"dtype": "f64", "length": 4}, "save": {"g0": "id"}},

  {"note": "J = total drag + total Fz at root incidence 0.04 rad, then 0.06 rad.", "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_grad_foiling", "kernel": "hw_grad_laplace_foiling_drag_f64",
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
     "pcgMaxIt": 400, "wFz": 1, "wMy": 0, "foilRef": "$foilRef", "foilTopo": "$foilTopo",
     "foilPos": {"x": -0.8, "y": 0, "z": -1.5}, "foilAngles": {"x": 0.04, "y": 0, "z": 0},
     "foilGeom": {"x": 0.3, "y": 0.3, "z": 0.6}, "foilSection": {"re": 0, "im": 0.12},
     "nuVisc": 1.09, "wakeLen": 8}},
   "expect": {"outputs.out": {"approx": 20112.6287, "rel": 1e-06}, "faultBits": 0}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave_grad_foiling", "kernel": "hw_grad_laplace_foiling_drag_f64",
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
     "pcgMaxIt": 400, "wFz": 1, "wMy": 0, "foilRef": "$foilRef", "foilTopo": "$foilTopo",
     "foilPos": {"x": -0.8, "y": 0, "z": -1.5}, "foilAngles": {"x": 0.06, "y": 0, "z": 0},
     "foilGeom": {"x": 0.3, "y": 0.3, "z": 0.6}, "foilSection": {"re": 0, "im": 0.12},
     "nuVisc": 1.09, "wakeLen": 8}},
   "expect": {"outputs.out": {"approx": 20156.9369, "rel": 1e-06}}},
  {"note": "d J / d incidence at 0.05 rad matches the difference of the two runs above divided by 0.02.",
   "tool": "run_grad",
   "arguments": {"bundle": "hullwave_grad_foiling", "kernel": "hw_grad_laplace_foiling_drag_f64",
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
     "pcgMaxIt": 400, "wFz": 1, "wMy": 0, "foilRef": "$foilRef", "foilTopo": "$foilTopo",
     "foilPos": {"x": -0.8, "y": 0, "z": -1.5}, "foilAngles": {"x": 0.05, "y": 0, "z": 0},
     "foilGeom": {"x": 0.3, "y": 0.3, "z": 0.6}, "foilSection": {"re": 0, "im": 0.12},
     "nuVisc": 1.09, "wakeLen": 8}},
   "expect": {
    "gradOutputs.out_foilAngles.x": {"approx": 2215.4, "rel": 0.002, "min": 2175, "max": 2403}}},

  {"note": "Optimizer loop on the root incidence, kept in a 1-element buffer so step_optimizer can update it.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 1}, "save": {"design": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$design", "values": [0.05]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 1}, "save": {"dGrad": "id"}},
  {"tool": "read_buffer", "arguments": {"id": "$design"}, "save": {"a0": "values.0"}},
  {"note": "J = drag - 0.1 * Fz: a credit of 0.1 N of drag per newton of lift.", "tool": "run_grad",
   "arguments": {"bundle": "hullwave_grad_foiling", "kernel": "hw_grad_laplace_foiling_drag_f64",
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
     "pcgMaxIt": 400, "wFz": -0.1, "wMy": 0, "foilRef": "$foilRef", "foilTopo": "$foilTopo",
     "foilPos": {"x": -0.8, "y": 0, "z": -1.5}, "foilAngles": {"x": "$a0", "y": 0, "z": 0},
     "foilGeom": {"x": 0.3, "y": 0.3, "z": 0.6}, "foilSection": {"re": 0, "im": 0.12},
     "nuVisc": 1.09, "wakeLen": 8}},
   "save": {"g": "gradOutputs.out_foilAngles.x"},
   "expect": {"primalOutputs.out_0": {"approx": -2000.236, "abs": 0.02},
    "gradOutputs.out_foilAngles.x": {"approx": -100.4, "rel": 0.02}}},
  {"tool": "write_buffer", "arguments": {"id": "$dGrad", "values": ["$g"]}},
  {"note": "Adam's first step moves the parameter by exactly lr against the gradient: 0.05 -> 0.052 rad.",
   "tool": "step_optimizer",
   "arguments": {"param_buffer": "$design", "grad_buffer": "$dGrad", "method": "adam", "lr": 0.002,
    "min": -0.1, "max": 0.1, "id": "foil"},
   "expect": {"step": 1, "clampedCount": 0}},
  {"tool": "read_buffer", "arguments": {"id": "$design"}, "save": {"a1": "values.0"},
   "expect": {"values.0": {"approx": 0.052, "abs": 1e-06}}},
  {"note": "J fell by about lr * |gradient| = 0.002 * 100.4 = 0.2 N.", "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_grad_foiling", "kernel": "hw_grad_laplace_foiling_drag_f64",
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
     "pcgMaxIt": 400, "wFz": -0.1, "wMy": 0, "foilRef": "$foilRef", "foilTopo": "$foilTopo",
     "foilPos": {"x": -0.8, "y": 0, "z": -1.5}, "foilAngles": {"x": "$a1", "y": 0, "z": 0},
     "foilGeom": {"x": 0.3, "y": 0.3, "z": 0.6}, "foilSection": {"re": 0, "im": 0.12},
     "nuVisc": 1.09, "wakeLen": 8}},
   "expect": {"outputs.out": {"approx": -2000.436, "abs": 0.02}}},

  {"note": "Free sinkage and trim with the foil: breakdown, converged wave state and circulation.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 8}, "save": {"diag": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 40}, "save": {"uStar": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 4}, "save": {"gStar": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave_grad_foiling", "kernel": "hw_foiling_steady_2dof_diag_f64",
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
     "wTh": 0, "foilRef": "$foilRef", "foilTopo": "$foilTopo",
     "foilPos": {"x": -0.8, "y": 0, "z": -1.5}, "foilAngles": {"x": 0.05, "y": 0, "z": 0},
     "foilGeom": {"x": 0.3, "y": 0.3, "z": 0.6}, "foilSection": {"re": 0, "im": 0.12},
     "nuVisc": 1.09, "wakeLen": 8, "g0": "$g0"},
    "out": {"out_0": "$diag", "out_1": "$uStar", "out_3": "$gStar"}},
   "save": {"att": "outputs.out_2"}, "expect": {"faultBits": 0}},
  {"note": "[J, hull drag, foil circulatory drag, foil profile drag, hull Fz, foil Fz, sinkage m, trim rad].",
   "tool": "read_buffer", "arguments": {"id": "$diag"},
   "expect": {"values.0": {"approx": 135.3922, "rel": 1e-05}, "values.4": {"max": 19990.79},
    "values.5": {"min": 0}, "values.6": {"approx": -0.0072, "abs": 0.0008}, "values.7": {"min": 0}}},
  {"note": "The @grad kernel returns the same objective. Warm-started from the diagnostic outputs.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_grad_foiling", "kernel": "hw_grad_steady_2dof_foiling_drag_f64",
    "inputs": {
     "grid": "$grid", "fsGrid": "$fs", "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
     "brickDims": {"nx": 11, "ny": 4, "nz": 5, "blockSize": 4, "bdx": 3, "bdy": 1, "bdz": 2,
      "cnx": 11, "cny": 4, "cnz": 5, "symAxis": 1},
     "brickGeom": {"fineOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "fineSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "coarseOrigin": {"x": -2.5, "y": 0, "z": -1.5},
      "coarseSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "symValue": 0},
     "pose": {"cg": {"x": 0, "y": 0, "z": 0}, "pivot": {"x": 0, "y": 0, "z": 0},
      "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}}, "demihullOffset": 0},
     "u0": "$uStar", "xShape": "$xShape", "wSig": [8.33333333333, [-16, [12, [-5.33333333333, 1]]]],
     "aMat": "$aMat", "kInv": "$kInv", "vy": "$vy", "vyInv": "$vyInv", "nuM": "$nuM", "h": 2,
     "rho": 1000, "grav": 9.81, "uFrame": 1.7, "upwind": 1, "betaMix": 0.5, "dims": [5, [4, 5]],
     "pcgTol": 1e-11, "pcgMaxIt": 400, "convTol": 1e-10, "convMaxIt": 150, "att0": "$att",
     "mass": 2037.797054, "aWp": 4.021239, "iL": 2.573593, "wZ": 0, "wTh": 0, "foilRef": "$foilRef",
     "foilTopo": "$foilTopo", "foilPos": {"x": -0.8, "y": 0, "z": -1.5},
     "foilAngles": {"x": 0.05, "y": 0, "z": 0}, "foilGeom": {"x": 0.3, "y": 0.3, "z": 0.6},
     "foilSection": {"re": 0, "im": 0.12}, "nuVisc": 1.09, "wakeLen": 8, "g0": "$gStar"}},
   "expect": {"outputs.out": {"approx": 135.3922, "rel": 1e-05}, "faultBits": 0}}
]
```

## Viewing results

- Plot the entries of `out_0` against speed, incidence or iteration with `open_view_plot` and
  `append_plot_points`.
- `out_1` holds `(eta, phiS / uFrame)` pairs. To see the waves, copy every second value (the
  `eta` entries) into an `f64` buffer of length `NF` with `read_buffer` and `write_buffer`, then
  `open_view_field(buffer=..., dims=[NX, NY], layout='xyz', mode='heightfield3d')`.
- `out_3` holds each panel's circulation divided by `uFrame`. `open_view_plot(y_buffer=<out_3>)`
  shows the spanwise loading, one chordwise row after another.
- To see the hull, copy `pool` and `coarse` to `f32` and render with `sdf_raymarch`. No kernel in
  this bundle turns the foil into a mesh.

## Pitfalls

- **Free-floating gradients are missing in Lam Studio.** `run_grad` runs on the Metal backend,
  where the backward pass of `hw_grad_steady_2dof_foiling_drag_f64` stops early: it returns
  `faultBits = 17` and zeros for every gradient, including `out_foilAngles`, `out_wZ` and
  `out_wTh`. Only `primalOutputs.out_0` is right. The same kernel compiled for the C99 backend is
  the one the repository validates against finite differences. Until this is fixed, use finite
  differences of `run_kernel` for the free-floating objective (warm-start each run from the
  diagnostic outputs), or the gradients of `hw_grad_laplace_foiling_drag_f64`.
- **`faultBits = 1` from `run_grad` on the Laplace kernel is expected.** The backward pass raises
  the divide-by-zero flag although the gradient is correct (it matches finite differences).
- **`nuVisc` in m^2/s.** Passing `1.09e-6` instead of `1.09` is not detected; the profile drag is
  then far too small (total drag 6.7 N instead of 12.0 N in the example).
- **The foil lifts at zero incidence.** The hull bends the flow at the foil. In the example an
  uncambered foil at zero incidence still carries 46 N at fixed attitude. Judge lift from the
  kernel, not from the incidence alone.
- **Short wake.** `wakeLen` of 7 spans (8 m in the example) is converged to 0.2% in drag; 2 m
  lowers the drag by 4%.
- **Coarse lattice.** Lift is within a few percent of lifting-line theory already at 1 x 4
  panels, but the foil's circulatory drag is not: in a test it changed by more than half between
  1 x 4 and 2 x 4 panels while lift changed by 1%. Compare designs on the same lattice.
- **`out_1` cannot be read unless pre-allocated.** The auto-allocated buffer has a complex element
  type that `read_buffer` rejects. It can still be passed on as `u0`. `out_0` and `out_3` are
  plain `f64` and readable either way.
- **Hull pitfalls apply.** `f32` bricks, wrong `dims` order, unreachable `mass` and coarse grids
  behave as described in the `hullwave_grad` and `hullwave_grad_2dof` guides.
