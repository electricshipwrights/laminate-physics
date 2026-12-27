---
title: HullWave Sigma-Grid Laplace Solvers
category: Hydrodynamics & Potential Flow
summary: Builds and solves the 3D potential-flow Laplace problem between a free surface and a hull given as an SDF brick; the base stage that hullwave_rk4 and hullwave_steady call every step.
---

# HullWave Sigma-Grid Laplace Solvers (`hullwave`)

Solves Laplace's equation for the velocity potential `phi` (water velocity is `grad phi`) in the
water between a flat bottom, a free surface of given shape `eta(x, y)` and a hull given as a
two-level SDF brick. The grid is a box in `x` and `y` whose layers stretch vertically to follow the
surface (a sigma grid), and the hull is cut out of the grid cells, so no mesh is needed. The flow is
inviscid and irrotational, and the surface must be single-valued (no breaking waves).

This bundle only builds and solves the linear system. The right-hand side, free-surface time
stepping and hull forces are in `hullwave_rk4`; the steady-state iteration is in `hullwave_steady`;
wave forcing and body motions, forces on a triangulated hull surface, and lifting foils continue in
`hullwave_coupled`, `hullwave_surface` and `hullwave_vlm`. If all you need is the steady wave drag
of a hull, with gradients, use `hullwave_grad` (`hw_grad_steady_wave_drag_f64`) instead: it is one
call.

## Conventions

- **Axes and units.** `z` is up, still water is `z = 0`, the bottom is flat at `z = -h`. Lengths in
  metres, `phi` in m^2/s. The downstream bundles assume the hull travels toward `+x` (bow at `+x`).
- **Grid.** `x` (`nx` values), `y` (`ny` values) and `sig` (`nz` values rising from `-1` at the
  bottom to `0` at the surface) are node coordinates; spacing may be non-uniform. Node
  `(ix, iy, iz)` sits at `(x[ix], y[iy], z)` with `z = -h + (sig[iz] + 1) * (eta[ix*ny + iy] + h)`.
  The four side walls (first and last `x` and `y` nodes) and the bottom are impermeable.
- **Index order.** Volume fields have `N = nx*ny*nz` values at index `(ix*ny + iy)*nz + iz`
  (`iz` fastest). Surface fields such as `eta` have `NF = nx*ny` values at index `ix*ny + iy`.
- **`dims` and `fineDims`** are the tuple `(nx, (ny, nz))`, written `[nx, [ny, nz]]`. They are
  required. `run_kernel`'s own `dims` argument is never needed: every dimension symbol is the length
  of one input buffer. `gridShape` (`i32`, length `N`) and `coarseShape` (`i32`, length of the
  coarse level) are zero-filled buffers that exist only to carry those lengths.
- **Top plane.** Nodes with `iz = nz - 1` lie on the free surface. They are not unknowns: the
  surface potential `phiS` is imposed there through the right-hand side.
- **Hull brick.** `pool`, `slots`, `coarse`, `brickDims` and `brickGeom` are a format-v2 two-level
  SDF brick: signed distance in metres, negative inside the hull. `load_sdf_brick` returns the three
  buffers as `buffers.pool`, `buffers.slots`, `buffers.coarse` (`f32`, `i32`, `f32`) plus `dims`
  and `geom`, which pass unchanged as `brickDims` and `brickGeom`. To bake one from triangles see
  the `sdf_mesh_bake` guide. A brick may have no fine blocks at all (`slots = [-1]`, a one-element
  `pool`, fine dims 1): then the SDF is the coarse grid's value plus the distance to the coarse
  grid's box. The coarse buffer holds `(cnx+2)*(cny+2)*(cnz+2)` values. One coarse node of value
  `-a` is a sphere of radius `a` centred on `coarseOrigin`; the worked example uses a 2 x 2 x 1
  grid to make a flat slab. For a tank with no hull, pass a brick that is positive everywhere, for
  example one coarse node of value `+10`.
- **`pose`** places the brick: a world point `p` is looked up in the brick at
  `pivot + R^T (p - cg)`, where `R` is the rotation of the unit quaternion `(w, x, y, z)` given as
  `quat: {wx: {re: w, im: x}, yz: {re: y, im: z}}`. No rotation is `w = 1`, rest 0. To move the hull
  by `d`, set `cg = d`. `demihullOffset` is 0 for a monohull.
- **`HwCutCellData`** (output of assemble), 20 scalars per node. Indices 0-5 are the face
  conductances `cx.re, cx.im, cy.re, cy.im, cz.re, cz.im`: open face area divided by node distance
  (metres) toward the `-x, +x, -y, +y, -z, +z` neighbour. 6-7 are `cXs, cYs`, the cross-term
  coefficients that account for surface slope (zero when `eta` is flat). 8 is `dex`, the
  conductance to the top-plane node above (non-zero only at `iz = nz - 2`; set to 1 on inactive
  nodes). 9 is `act`: 1 for an unknown, 0 for a node inside the hull or on the top plane. 10 is
  `phiSdf`, the hull SDF at the node. 11-13 is `hullS`, the area vector (m^2) of the hull surface
  inside this node's cell, pointing out of the hull into the water; zero in cells the hull does not
  cut. 14-16 is `hullXB`, the nearest point on the hull; 17-19 is `hullNB`, the unit normal there,
  pointing out of the hull.
- **`HwCutCellOp`** is the first 10 of those scalars. **`HwMgCell`** is 9 scalars:
  `cx.re, cx.im, cy.re, cy.im, cz.re, cz.im, invDiag, dex, act`.
- **Operator.** `A` is minus the Laplacian in flux form: at an active node,
  `(A v)_i = sum_j c_ij (v_i - v_j) + dex_i v_i`, the net volume flux leaving the cell. The system
  is `A phi = rhs` with `rhs_i = dex_i * phiS - V . hullS_i`, where `V` is the hull's velocity;
  `hw1_cutcell_rhs_*` in `hullwave_rk4` builds it.
- **`useCross`.** 0 gives the 7-point operator, 1 adds the cross terms. Use 1 whenever `eta` is not
  flat, and pass the same value to the rhs, apply and solve kernels.
- **Precision.** The reference pipeline runs the `_f32` kernels (the source labels them for the
  Metal GPU, and loaded bricks are `f32`); the `_f64` twins are for checking against exact numbers,
  as the worked example does. All buffers in one chain must have the same precision.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `hw1_cutcell_assemble_f32` | assemble | Takes the grid (`x`, `y`, `sig`, `eta`, `h`), the hull brick and `pose`. Measures how much of every cell face is open water (2 x 2 samples of the SDF per face) and returns `HwCutCellData` for each node: conductances, active mask, and in cells cut by the hull the area vector, nearest hull point and normal. Rerun whenever `eta` or `pose` changes. |
| `hw1_cutcell_assemble_f64` | assemble | `f64` twin of `hw1_cutcell_assemble_f32`. |
| `hw_mg_coarsen_f32` | multigrid | One coarsening step. Takes one level's `HwMgCell` buffer (`fine`) and that level's `fineDims`, returns the next coarser level, whose dims are `(n + 1) / 2` per axis (integer division). `coarseShape` must have the coarse level's node count. |
| `hw_mg_coarsen_f64` | multigrid | `f64` twin of `hw_mg_coarsen_f32`. |
| `hw1_cutcell_solve_f32` | solve | Solves `A phi = rhs` by conjugate gradients preconditioned with a 5-level multigrid V-cycle, starting from `x0`. Needs `op` and the four coarse levels `mg1..mg4`. `tol` is the residual norm relative to the norm of `rhs`. Returns `phi` (`N` values), zero wherever `act = 0`. `faultBits = 16` means it stopped at `maxIt` without reaching `tol`. |
| `hw1_cutcell_solve_f64` | solve | `f64` twin of `hw1_cutcell_solve_f32`. |
| `hw1_cutcell_apply_f32` | diagnostic | Returns `A v` for any field `v`: at active nodes the net flux leaving the cell, elsewhere `v` unchanged. `A phi - rhs` is the residual of a solve. |
| `hw1_cutcell_apply_f64` | diagnostic | `f64` twin of `hw1_cutcell_apply_f32`. |
| `hw2_ghost_classify_project_f32` | ghost rows | First step of the alternative wall treatment. Returns `HwGhostGeom` per node: class 0 (inside the hull, no water neighbour), 1 (water), 2 (water on the top plane), 3 (ghost: inside the hull with water among its 26 neighbours), the SDF, and for ghost nodes the nearest hull point and normal. |
| `hw2_ghost_classify_project_f64` | ghost rows | `f64` twin of `hw2_ghost_classify_project_f32`. |
| `hw2_ghost_apply_f32` | ghost rows | Returns `A u` for the ghost-row system: the Laplacian at water nodes, and at ghost node `g` the row `gDiag[g]*u + sum_m gVal[g*kMax + m] * u[gIdx[g*kMax + m]]` (`kMax` at most 48) that imposes the hull boundary condition. `fOp`, `gDiag`, `gIdx` and `gVal` come from host code, not from a kernel. |
| `hw2_ghost_apply_f64` | ghost rows | `f64` twin of `hw2_ghost_apply_f32`. |
| `hw2_ghost_solve_f32` | ghost rows | Solves the ghost-row system by BiCGSTAB with a multigrid preconditioner. Same host-built inputs as `hw2_ghost_apply_f32`, plus `mg1..mg4`, `rhs`, `x0`, `tol`, `maxIt`. |
| `hw2_ghost_solve_f64` | ghost rows | `f64` twin of `hw2_ghost_solve_f32`. |

## Pipeline

Use the cut-cell path (`hw1_*`). It is the one the downstream bundles are built on.

1. Write `x`, `y`, `sig`, `eta` and a zero `gridShape`; load or build the hull brick.
2. `hw1_cutcell_assemble_*` gives `cut` (20 scalars per node).
3. Repack `cut` into the two layouts the solver wants. `op` is the first 10 scalars of every node.
   The level-0 multigrid buffer `mg0` is, per node, scalars 0-5, then 0, then scalars 8 and 9 (the
   `invDiag` slot of level 0 is not read). No shipped kernel does this repack: see below.
4. `hw_mg_coarsen_*` four times: `mg0 -> mg1 -> mg2 -> mg3 -> mg4`. Each call gets the dims of its
   input level as `fineDims` and a `coarseShape` sized for its output level. For a 41 x 21 x 13 grid
   the levels are 21 x 11 x 7, 11 x 6 x 4, 6 x 3 x 2 and 3 x 2 x 1.
5. Build `rhs` with `hw1_cutcell_rhs_*` from `hullwave_rk4` (inputs: `cut`, the surface potential,
   the hull velocity).
6. `hw1_cutcell_solve_*` with `op`, `mg1..mg4`, `rhs` and a starting guess `x0` (zeros, or the
   previous `phi` when stepping in time). The reference drivers use `tol = 2e-7` and `maxIt = 30`
   in `f32`.
7. Repeat steps 2-6 every time `eta` or the hull pose changes. In a time-stepping run that is every
   Runge-Kutta stage.

The reference drivers (`scripts/validate_hullwave_*.py`) do step 3 in host code between kernel
calls. Through MCP the only practical way on a real grid is a helper compiled once with
`compile_lay(bundle='hwpack', source=...)`. This source was compiled and run in Lam Studio; replace
`F32`/`f32` by `F64`/`f64` for the `f64` twins. `opShape` and `mgShape` are zero `i32` buffers of
length `10*N` and `9*N`, and `cut` is the assemble output as it comes back:

```
package guide.hwpack

kernel def hw_pack_op_f32[N20, N10](cut: Buf[F32, N20], opShape: Buf[I32, N10]): Buf[F32, N10] = {
  View.map(0 until N10, opShape) { (i, s) =>
    val n = i / 10
    cut(n * 20 + (i - n * 10))
  }.toBuf
}

kernel def hw_pack_mg0_f32[N20, N9](cut: Buf[F32, N20], mgShape: Buf[I32, N9]): Buf[F32, N9] = {
  val zero: F32 = 0.0
  View.map(0 until N9, mgShape) { (i, s) =>
    val n = i / 9
    val k = i - n * 9
    if (k < 6) { cut(n * 20 + k) } else if (k == 6) { zero } else { cut(n * 20 + k + 1) }
  }.toBuf
}
```

The ghost-row path (`hw2_*`) stops after `hw2_ghost_classify_project_*` unless you have host code:
the fluid operator `fOp` and the ghost rows are fitted on the host
(`scripts/validate_hullwave_m1.py`) and no kernel produces them.

## Worked example

A tank 2 m by 2 m and 1 m deep with a flat free surface. The hull is a horizontal plate that fills
the tank below `z = -0.5` and moves up at `W = 0.4` m/s, like a piston. With `phiS = 0` the exact
solution is `phi = W * z`: a uniform upward velocity `W`. The grid is 2 x 2 x 5, with node planes at
`z = -1, -0.75, -0.5, -0.25, 0`, so `phi` must be `-0.2` on the plate and `-0.1` one node above it.
Nodes inside the plate and on the top plane come back as 0.

The checks follow the physics. Each grid column owns 1 m^2 of plate, so the node on the plate has
`hullS = (0, 0, 1)`. The right-hand side is `-W * hullS.z = -0.4` in those four cells and zero
elsewhere, so its mean over 20 nodes is `-0.08`: the total is the volume flux the plate pushes in.
After the solve, `A phi` reproduces that: `-0.4` at the plate node (0.4 m^3/s enters the cell through
the hull face) and 0 one node up (what flows in from below leaves through the top).

The example writes `op` and `mg0` as literal numbers because a worked example cannot call
`compile_lay`. They are exactly the repack of step 3 applied to the assemble output, one node per
line; the `read_buffer` after assemble shows the row they are copied from. It runs
`hw1_cutcell_assemble_f64`, `hw_mg_coarsen_f64`, `hw1_cutcell_solve_f64` and `hw1_cutcell_apply_f64`,
plus `hw1_cutcell_rhs_f64` from `hullwave_rk4`. It does not run the ghost-row kernels.

```json lamp-example
[
  {"note": "Grid: 2 x 2 x 5 nodes, x and y from 0 to 2 m, depth h = 1 m, flat surface (eta = 0).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 2}, "save": {"x": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$x", "values": [0.0, 2.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 2}, "save": {"y": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$y", "values": [0.0, 2.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 5}, "save": {"sig": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$sig", "values": [-1.0, -0.75, -0.5, -0.25, 0.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 4}, "save": {"eta": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 20}, "save": {"gridShape": "id"}},

  {"note": "Hull brick with no fine blocks. A 2 x 2 x 1 coarse grid (48 padded values) of -1 centred on z = -1.5 is a slab from z = -2.5 to z = -0.5.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 1}, "save": {"pool": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1}, "save": {"slots": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$slots", "values": [-1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 48}, "save": {"coarse": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$coarse", "values": [
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]}},

  {"note": "Assemble. The output is pre-allocated as flat f64 (20 per node) so it can be read.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 400}, "save": {"cut": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave", "kernel": "hw1_cutcell_assemble_f64",
                 "inputs": {"x": "$x", "y": "$y", "sig": "$sig", "eta": "$eta", "gridShape": "$gridShape",
                            "h": 1.0, "dims": [2, [2, 5]],
                            "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
                            "brickDims": {"nx": 1, "ny": 1, "nz": 1, "blockSize": 8, "bdx": 1, "bdy": 1, "bdz": 1,
                                          "cnx": 2, "cny": 2, "cnz": 1, "symAxis": -1},
                            "brickGeom": {"fineOrigin": {"x": -10.0, "y": -10.0, "z": -1.5},
                                          "fineSpacing": {"x": 1.0, "y": 1.0, "z": 1.0},
                                          "coarseOrigin": {"x": -10.0, "y": -10.0, "z": -1.5},
                                          "coarseSpacing": {"x": 20.0, "y": 20.0, "z": 1.0},
                                          "symValue": 0.0},
                            "pose": {"cg": {"x": 0.0, "y": 0.0, "z": 0.0}, "pivot": {"x": 0.0, "y": 0.0, "z": 0.0},
                                     "quat": {"wx": {"re": 1.0, "im": 0.0}, "yz": {"re": 0.0, "im": 0.0}},
                                     "demihullOffset": 0.0}},
                 "out": {"out": "$cut"}},
   "expect": {"faultBits": 0}},
  {"note": "Node (0, 0, 2) lies on the plate: conductance 4 upward, active, hullS = (0, 0, 1) m^2, hull point at z = -0.5, normal +z.",
   "tool": "read_buffer", "arguments": {"id": "$cut", "element_offset": 40, "count": 20},
   "expect": {"values.1": {"approx": 0.0625, "rel": 1e-9},
              "values.5": {"approx": 4.0, "rel": 1e-9},
              "values.9": 1,
              "values.13": {"approx": 1.0, "rel": 1e-9},
              "values.16": {"approx": -0.5, "rel": 1e-9},
              "values.19": {"approx": 1.0, "rel": 1e-9}}},

  {"note": "op: the first 10 scalars of each node (cx.re, cx.im, cy.re, cy.im, cz.re, cz.im, cXs, cYs, dex, act).",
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
  {"note": "mg0: per node the 6 conductances, 0 for invDiag, then dex and act.",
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

  {"note": "Four coarsenings: 2x2x5 -> 1x1x3 -> 1x1x2 -> 1x1x1 -> 1x1x1. coarseShape has the output level's node count.",
   "tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 3}, "save": {"shape1": "id"}},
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

  {"note": "Right-hand side: surface potential 0, plate moving up at 0.4 m/s.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 4}, "save": {"phiS": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave_rk4", "kernel": "hw1_cutcell_rhs_f64",
                 "inputs": {"cutData": "$cut", "phiD": "$phiS",
                            "uBody": {"x": 0.0, "y": 0.0, "z": 0.4},
                            "omega": {"x": 0.0, "y": 0.0, "z": 0.0},
                            "xG": {"x": 0.0, "y": 0.0, "z": 0.0},
                            "dims": [2, [2, 5]], "useCross": 0}},
   "save": {"rhs": "outputs.out"}, "expect": {"faultBits": 0}},
  {"note": "Total = -W * plate area = -1.6 m^3/s, in the 4 cells on the plate.",
   "tool": "buffer_stats", "arguments": {"id": "$rhs"},
   "expect": {"mean": {"approx": -0.08, "rel": 1e-9}, "nonzeroCount": 4}},

  {"note": "Solve from a zero start. faultBits 16 would mean not converged.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 20}, "save": {"x0": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave", "kernel": "hw1_cutcell_solve_f64",
                 "inputs": {"op": "$op", "mg1": "$mg1", "mg2": "$mg2", "mg3": "$mg3", "mg4": "$mg4",
                            "rhs": "$rhs", "x0": "$x0", "dims": [2, [2, 5]], "useCross": 0,
                            "tol": 1e-10, "maxIt": 30}},
   "save": {"phi": "outputs.out"}, "expect": {"faultBits": 0}},
  {"note": "First column, bottom to top: 0 inside the plate, phi = W * z on the plate and above it, 0 on the top plane.",
   "tool": "read_buffer", "arguments": {"id": "$phi", "element_offset": 0, "count": 5},
   "expect": {"values.0": 0, "values.1": 0,
              "values.2": {"approx": -0.2, "rel": 1e-8},
              "values.3": {"approx": -0.1, "rel": 1e-8},
              "values.4": 0}},

  {"note": "Check: A phi equals the right-hand side, -0.4 on the plate and 0 above.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave", "kernel": "hw1_cutcell_apply_f64",
                 "inputs": {"v": "$phi", "op": "$op", "dims": [2, [2, 5]], "useCross": 0}},
   "save": {"aphi": "outputs.out"}},
  {"tool": "read_buffer", "arguments": {"id": "$aphi", "element_offset": 0, "count": 5},
   "expect": {"values.2": {"approx": -0.4, "rel": 1e-8},
              "values.3": {"approx": 0.0, "abs": 1e-8}}}
]
```

## Viewing results

- `phi`: `open_view_field(buffer=<phi>, dims=[nx, ny, nz], layout='xyz', mode='slice2d', axis='z')`.
  `layout='xyz'` is required: the default layout assumes `x` fastest and shows these buffers
  scrambled. The view is in index space, so the sigma layers appear flat.
- Surface fields (`eta`, `phiS`): the same call with `dims=[nx, ny]` and `layout='xyz'`.
- To check a solve, compare the output of `hw1_cutcell_apply_*` with `rhs` at a few nodes using
  `read_buffer`, as the example does, and check `faultBits`.
- `cut`, `op` and the multigrid levels are struct buffers and cannot be viewed directly.

## Pitfalls

- **Skipping the repack fails silently.** Passing the assemble output directly as `op` or as `fine`
  is accepted (`faultBits = 0`) and reads misaligned rows. `op` must have 10 scalars per node and
  `mg0` 9.
- **Zeros are not results.** `hw1_cutcell_solve_*` returns 0 at nodes inside the hull and on the
  whole top plane. The potential on the top plane is `phiS`, which you supplied.
- **`faultBits = 16`** from a solve means `maxIt` ran out; the returned `phi` is the last iterate.
  Raise `maxIt` or start from a better `x0`. On a 9 x 9 x 9 grid around a sphere with
  `tol = 1e-10`, `maxIt = 8` faulted and 12 converged.
- **Stale operator.** `cut`, `op` and all four coarse levels depend on `eta` and on `pose`. After
  either changes, redo assemble, repack and the four coarsenings before solving.
- **Mixed precision.** An `f32` buffer passed to an `_f64` kernel is not rejected: the call returned
  `faultBits = 8` and a truncated output.
- **Unreadable outputs.** Outputs of struct type (`cut`, the multigrid levels, the ghost
  classification) cannot be read by `read_buffer` or `buffer_stats` unless you pre-allocate a flat
  buffer and pass it through `out`. `HwGhostGeom` mixes an `i32` class with floats: pass an `i32`
  buffer of 8 values per node (`_f32`) or 16 per node (`_f64`) and read the class at the first
  index of each node.
- **Resolution.** The hull is seen only through face open fractions. A sphere one grid cell in
  radius gave a buoyancy force 13% low; a Wigley hull on an 81 x 33 x 17 grid gave its displaced
  volume within 0.5%. Put several cells across the smallest hull dimension.
- **`dims` order.** `[nx, [ny, nz]]`, not `[nx, ny, nz]`. Omitting it gives
  `Expected object for 'Tuple2'`.
- **One row of nodes.** A grid with `ny = 1` assembles without error and has no active nodes,
  because the cells have zero width. Use at least 2 nodes in each horizontal direction.
- **First call is slow.** The first call into the bundle took about 20 s while its shaders
  compiled. Later calls take milliseconds.
