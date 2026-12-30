---
title: HullWave Triangulated-Hull Forces
category: Hydrodynamics & Potential Flow
summary: Clips a triangulated hull at the free surface and integrates hydrostatic and hydrodynamic pressure forces and added mass over it, using least-squares fits of the hullwave grid potential.
---

# HullWave Triangulated-Hull Forces (`hullwave_surface`)

Computes the forces on a hull from its own triangle mesh instead of from the grid's cut cells. The
hull triangles are clipped at the instantaneous free surface; a weighted least-squares (WLS) fit of
the grid potential near each wetted triangle gives the water velocity on the hull; and the
Bernoulli pressure is integrated over the triangles. A transom (a flat, cut-off stern) can be
treated as wet, partly dry or dry.

The bundle does not solve for the potential. It works on the output of the `hullwave` Laplace solve
and replaces the cut-cell force and added-mass kernels of `hullwave_rk4` and `hullwave_coupled`
where accuracy at the waterline or transom matters. The clip and hydrostatics kernels need no grid
and no solve, so they also serve alone for displacement, buoyancy and wetted area of a mesh in any
pose under any surface shape.

## Conventions

- **Units and axes.** SI. `z` is up, still water is `z = 0`, the bow points toward `+x`. Forces in
  N, moments in N·m about `xG`, potentials in m^2/s.
- **Precision.** Every kernel has an `_f32` and an `_f64` twin with the same inputs. The reference
  time stepper runs the `_f32` kernels on the Metal GPU; the `_f64` twins are for checks against
  exact values, as in the example. `hw_wls_eval_f32` does its fit in double precision internally.
  Layouts below are in scalar slots: use an `f64` or `f32` buffer with that many slots per element,
  and one precision for a whole chain.
- **Grid inputs.** As in the `hullwave` guide: volume fields have `nx*ny*nz` values at index
  `(ix*ny + iy)*nz + iz`, with `iz = nz - 1` the free-surface plane; surface fields (`eta`, `phiS`)
  have `nx*ny` values at `ix*ny + iy`; `sig` rises from -1 (bottom) to 0 (surface) and
  `z = -h + (sig + 1) * (eta + h)`; `dims = [nx, [ny, nz]]`. Here `dims2 = [nx, ny]`. `cutData` is
  the 20-slot-per-node output of `hullwave`'s `hw1_cutcell_assemble_*` for the same hull, pose and
  `eta`.
- **Hull triangles (`tris`, `HwSurfTri`).** 13 slots per triangle, in body coordinates: `v0`, `v1`,
  `v2` (3 each), `nBody` (3: the unit normal pointing out of the hull into the water), `flags` (an
  integer). `flags` bit 0 (value 1) marks a deck triangle, bit 1 (value 2) a transom triangle. The
  kernels take the normal from `nBody`; the vertex order does not matter.
- **`flags` in a float buffer.** `write_buffer` writes whole floats, so write the float that has
  the integer's bit pattern. In `f64`: 0 is `0.0`, 1 is `5e-324`, 2 is `1e-323`, 3 is `1.5e-323`.
  In `f32`: 1 is `1.401298464324817e-45`, 2 is `2.802596928649634e-45`.
- **Pose.** `hw_surf_clip_*` maps a body point `v` to `xG + R (v - pivot)`. `quat` is a unit
  quaternion `(w, x, y, z)` written `{"wx": {"re": w, "im": x}, "yz": {"re": y, "im": z}}`;
  `(cos(a/2), sin(a/2), 0, 0)` heels the hull by `a` about `+x`.
- **Wetted triangles (`wetTris`, `HwWetTri`).** 18 slots each, in world coordinates: `p0`, `p1`,
  `p2`, `n` (3 each), centroid `xc` (3), `area` (m^2), `green` (1 if it came from a deck triangle),
  `transom` (1 if from a transom triangle). Body triangle `k` owns slots `2k` and `2k + 1`: a
  triangle cut by the surface leaves one or two wet pieces. A slot with `area = 0` is unused. A
  vertex counts as wet when it lies below `eta` interpolated to its `(x, y)`.
- **`HwHydrostatics`** (returned inline): `force` (N; the integral of `rho * grav * z * n`),
  `moment` about `xG`, `volume` (m^3; `force.z / (rho * grav)`, the displaced volume when the
  surface is at `z = 0`), `wettedArea` (m^2), `greenWater` (number of wet pieces that came from
  deck triangles), `transomArea` (m^2 of wet transom, projected on the `y-z` plane) and
  `transomDepth` (m; depth of the deepest wet transom vertex below `z = 0`).
- **WLS queries (`HwWlsQuery`).** 8 slots: `pos` (3), `norm` (3; unit, into the water), `gn` (the
  hull's own normal velocity at `pos`, which the water must match), `active` (1 to evaluate, 0 to
  skip).
- **WLS results (`HwWlsResult`).** 14 slots: `phiVal`, `gradPhi` (3), `hessN` (3; the second
  derivative matrix of the potential times `norm`), `hessDiag` (`xx, yy, zz`), `hessOff`
  (`xy, xz, yz`), `ok` (integer 1 or 0; read through a float buffer, 1 shows as `5e-324` in `f64`
  and `1.4e-45` in `f32`). The component of `gradPhi` along `norm` is `gn` exactly; the rest comes
  from the fit. With `ok = 0` the result is the fallback `phiVal = 0`, `gradPhi = gn * norm`.
- **Velocities.** The grid moves along `+x` at `uFrame`. In this bundle `uBody` is the hull's
  velocity relative to the grid (the velocity `vG` of its centre of gravity; zero for a hull held
  in the grid), and the kernels add `uFrame` themselves. This differs from `hullwave_rk4` and
  `hullwave_coupled`, whose `uBody` includes `uFrame`. `omega` is the angular velocity (rad/s)
  about `xG`.
- **Modes.** `modeIdx` 0, 1, 2 are unit velocities along `x, y, z`; 3, 4, 5 are unit rotation rates
  about `x, y, z` through `xG`.
- **Forces.** `HwForceBreakdown` (returned inline) has `force`, `moment`, and the parts of
  `force.x` and `force.z`: `fxHydro`, `fxSteady`, `fxUnsteady`, `fzHydro`. The pressure is
  `p = -rho * (psi0 - uFrame * phi_x + |grad phi|^2 / 2 + grav * z)`, where `psi0` is the time
  derivative of the potential (see `hullwave_coupled`). `HwWrench` has `force` and `moment`.
- **Transom fractions.** `transomDryFrac` in 0..1 removes that fraction of the hydrostatic pressure
  from transom triangles; `transomSepFrac` removes that fraction of the inviscid velocity and `psi0`
  terms and replaces them on the still-submerged transom fraction `1 - transomDryFrac` with the
  separated recirculating base suction `-0.14 * transomSepFrac * (1 - transomDryFrac) * rho * uFrame^2 / 2`
  (counted in `fxSteady`). Both 0 is an unseparated potential-flow transom; `transomSepFrac = 1`
  with `transomDryFrac = 0` is a separated wet transom, and `transomDryFrac = 1` is a fully
  ventilated atmospheric transom. In its automatic mode the reference driver computes
  `FrT = U / sqrt(grav * transomDepth)`, `s = clamp(FrT - 1.5, 0, 1)` and
  `transomDryFrac = s^2 * (3 - 2 s)` (wet below `FrT = 1.5`, dry above 2.5), with
  `transomSepFrac = 1`.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `hw_surf_clip_f64` | step 2 | Moves `tris` to world coordinates for pose `xG`, `pivot`, `quat`, cuts each triangle at the free surface `eta` and returns the wet pieces (`2 * NT` slots). `outShape` is a zero `i32` buffer of length `2 * NT`. |
| `hw_surf_clip_f32` | step 2 | `f32` twin. |
| `hw_surf_hydrostatics_f64` | step 3 | Integrates hydrostatic pressure over `wetTris`: buoyancy force and moment, displaced volume, wetted area, deck wetting, wet transom area and depth. |
| `hw_surf_hydrostatics_f32` | step 3 | `f32` twin. |
| `hw_surf_wls_queries_f64` | step 5 | One query per wetted-triangle slot at its centroid, with `gn = ((uFrame + uBody.x, uBody.y, uBody.z) + omega x (xc - xG)) . n`. Unused slots give inactive queries. |
| `hw_surf_wls_queries_f32` | step 5 | `f32` twin. |
| `hw_wls_eval_f64` | step 6 | For each active query, fits a third-degree polynomial that satisfies Laplace's equation to the values of `phi` at grid nodes on the water side of the query point, with the normal derivative fixed to `gn`. Top-plane values are read from `phiS`. Returns value, gradient and second derivatives at the query point. |
| `hw_wls_eval_f32` | step 6 | `f32` twin; fits in double precision. |
| `hw_surf_forces_f64` | step 7 | Integrates the pressure over `wetTris` using the fitted gradient (`wlsRes`), with the transom fractions applied to transom triangles. `usePsi0 = 0` leaves out the `psi0` term (steady flow); `usePsi0 = 1` interpolates `psi0` from the grid, reading top-plane values from `psi0Top`. |
| `hw_surf_forces_f32` | step 7 | `f32` twin. |
| `hw_surf_modal_wls_queries_f64` | step 8 | Queries for the unit motion `modeIdx`: `gn` is the normal velocity of the hull surface in that mode, `n_k` for a translation and `((xc - xG) x n)_k` for a rotation. |
| `hw_surf_modal_wls_queries_f32` | step 8 | `f32` twin. |
| `hw_surf_modal_wrench_wls_f64` | step 8 | Added-mass column of one mode, `-rho * integral(psi_j * n)` and its moment about `xG`, from WLS results of the modal potential `psi_j`. Triangles whose fit has `ok = 0` are left out. |
| `hw_surf_modal_wrench_wls_f32` | step 8 | `f32` twin. |
| `hw_surf_modal_wrench_f64` | step 8 | The same column without a fit: `psi_j` is interpolated linearly from the grid nodes to three points on each wet triangle. |
| `hw_surf_modal_wrench_f32` | step 8 | `f32` twin. |
| `hw_cutcell_wls_queries_f64` | step 9 | Queries at the hull points of grid cut cells instead of at triangles: for each node index in `hullIndices`, `pos = hullXB`, `norm = hullNB`, `gn` as in `hw_surf_wls_queries_*`. Nodes that are not active cut cells give inactive queries. |
| `hw_cutcell_wls_queries_f32` | step 9 | `f32` twin. |
| `hw_wls_psi0_rhs_f64` | step 9 | Right-hand side of the `psi0` Laplace problem for a moving hull, using WLS results at the cut cells (`wlsHull`, looked up through `cellToHull`) for the velocity and curvature terms. `psi0Dir` is the surface value of `psi0`. Replaces `hw1_cutcell_psi0_rhs_*` of `hullwave_coupled`. |
| `hw_wls_psi0_rhs_f32` | step 9 | `f32` twin. |

## Pipeline

Steady force on a hull at speed `U` (steps 1-7), then the extra steps of a 6-DOF run.

1. Once: write `tris` in body coordinates and allocate a zero `i32` `outShape` of length `2 * NT`.
2. `hw_surf_clip_*` with the current `eta` and pose gives `wetTris`.
3. `hw_surf_hydrostatics_*` gives buoyancy, volume and `transomDepth`. Use them for sinkage and
   trim, and to choose `transomDryFrac`.
4. Solve for `phi` on the grid as in the `hullwave` and `hullwave_rk4` guides (assemble, repack,
   coarsen, right-hand side, `hw1_cutcell_solve_*`), using an SDF brick of the same hull.
5. `hw_surf_wls_queries_*` with `uFrame = U` and the hull's motion relative to the grid.
6. `hw_wls_eval_*` on `phi` and the surface potential `phiS`. `rowShape` and `augShape` are `i32`
   placeholders whose contents and lengths are not used; one element each is enough.
   `radiusFactor = 2.5` is the reference value. Pass the current rigid-body pose (`xG`, `pivot`,
   `quat`) and `demihullOffset` (`0.0` for a monohull, or half the centreplane spacing `s / 2` of
   a symmetric catamaran matching `pose.demihullOffset` in `hw1_cutcell_assemble_*`) so fits on
   inboard tunnel and outboard lateral faces evaluate the per-demihull centreplane guard in the
   exact body frame (`y_body = (R * e_y) . (p - xG) + pivot.y = ±demihullOffset`) across full
   6-DOF heave, pitch, sway, roll and yaw motion.
7. `hw_surf_forces_*` with `usePsi0 = 0` and zero `psi0`, `psi0Top` buffers. Wave resistance is
   `-force.x`.
8. Added mass (one column per free mode `j`): solve the modal potential `psi_j` as in the
   `hullwave_coupled` guide, then run `hw_surf_modal_wls_queries_*`, `hw_wls_eval_*` with
   `phi = psi_j` and a zero buffer as `phiS`, and `hw_surf_modal_wrench_wls_*`. Column `j` of the
   6 by 6 added-mass matrix is `(force.x, force.y, force.z, moment.x, moment.y, moment.z)`.
   `hw_surf_modal_wrench_*` on `psi_j` is the cheaper alternative.
9. Unsteady pressure: `psi0Dir` is the surface value of `psi0`, one per surface node,
   `dPhiS/dt - w * dEta/dt` from the rates of `hw_fs_rhs_*` (the `hullwave_coupled` guide has a
   helper kernel for it). If the hull is moving relative to the grid, run
   `hw_cutcell_wls_queries_*`, `hw_wls_eval_*` on `phi` and `hw_wls_psi0_rhs_*`; otherwise use
   `hw1_cutcell_psi0_rhs_*` from `hullwave_coupled`. Solve for `psi0`, then call
   `hw_surf_forces_*` with `usePsi0 = 1`, `psi0` and `psi0Top = psi0Dir`.

For step 9 the reference driver lists the active cut cells in `hullIndices` and writes each one's
position in that list to `cellToHull` (-1 elsewhere). Through MCP it is easier to pass both as the
same `i32` buffer holding `0, 1, ..., N - 1`: every node gets a query, nodes that are not cut cells
give inactive queries, and the right-hand side comes out identical.

## Worked example

A box hull 2 m long, 1 m wide and 1 m high floats at a draft of 0.5 m in a flat sea, in a grid
that moves at `U = 2` m/s. The stern face (`x = -1`) is flagged as a transom and the top as deck.
Expected values:

- Clip: the two bottom triangles are fully wet, the deck is dry, and each side triangle is cut at
  `z = 0`. Wetted area is the bottom plus the four half sides: `2 + 2 * 1 + 2 * 0.5 = 5` m^2.
- Hydrostatics: displaced volume `2 * 1 * 0.5 = 1` m^3, buoyancy `1000 * 9.81 * 1 = 9810` N, wet
  transom `1 * 0.5 = 0.5` m^2 reaching 0.5 m deep, no water on deck.
- The Laplace solve is not run. The example uses `phi = U * x`, the potential of water carried
  along with the hull, which satisfies the hull condition exactly (`gn = U * n.x` on every
  triangle). The fit must return `phiVal = U * xc.x`, `gradPhi = (U, 0, 0)` and zero second
  derivatives.
- For that flow the velocity term of the pressure is `-U * U + U^2 / 2 = -U^2 / 2` everywhere, a
  uniform excess pressure of `rho * U^2 / 2 = 2000` Pa. On the 2 m^2 bottom it adds 4000 N, so
  `force.z = 9810 + 4000 = 13810` N; on bow and stern it cancels, so `force.x = 0`.
- With `transomDryFrac = 1` the stern carries no hydrostatic pressure. The bow's hydrostatic push
  is then unbalanced: `force.x = -rho * grav * T^2 / 2 * B = -1000 * 9.81 * 0.125 = -1226.25` N,
  acting two thirds of the draft down (`z = -1/3`), so `moment.y = 408.75` N·m.

```json lamp-example
[
  {"note": "Hull: a box 2 x 1 x 1 m centred on the origin, 12 triangles x 13 f64 (v0, v1, v2, nBody, flags). Rows: bottom, deck (flags 1 = 5e-324), stern (flags 2 = 1e-323), bow, +y side, -y side.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 156}, "save": {"tris": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$tris", "values": [
    -1, -0.5, -0.5,   -1, 0.5, -0.5,   1, 0.5, -0.5,   0, 0, -1,   0,
    -1, -0.5, -0.5,   1, 0.5, -0.5,   1, -0.5, -0.5,   0, 0, -1,   0,
    -1, -0.5, 0.5,   1, -0.5, 0.5,   1, 0.5, 0.5,   0, 0, 1,   5e-324,
    -1, -0.5, 0.5,   1, 0.5, 0.5,   -1, 0.5, 0.5,   0, 0, 1,   5e-324,
    -1, -0.5, -0.5,   -1, -0.5, 0.5,   -1, 0.5, 0.5,   -1, 0, 0,   1e-323,
    -1, -0.5, -0.5,   -1, 0.5, 0.5,   -1, 0.5, -0.5,   -1, 0, 0,   1e-323,
    1, -0.5, -0.5,   1, 0.5, -0.5,   1, 0.5, 0.5,   1, 0, 0,   0,
    1, -0.5, -0.5,   1, 0.5, 0.5,   1, -0.5, 0.5,   1, 0, 0,   0,
    -1, 0.5, -0.5,   -1, 0.5, 0.5,   1, 0.5, 0.5,   0, 1, 0,   0,
    -1, 0.5, -0.5,   1, 0.5, 0.5,   1, 0.5, -0.5,   0, 1, 0,   0,
    -1, -0.5, -0.5,   1, -0.5, -0.5,   1, -0.5, 0.5,   0, -1, 0,   0,
    -1, -0.5, -0.5,   1, -0.5, 0.5,   -1, -0.5, 0.5,   0, -1, 0,   0]}},

  {"note": "Surface grid: 9 x 9 nodes from -2 to 2 m, flat surface (eta stays zero).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"x": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$x", "values": [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"y": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$y", "values": [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 81}, "save": {"eta": "id"}},

  {"note": "Clip. outShape has exactly 2 * 12 entries; the output is pre-allocated as 24 x 18 f64 so it can be read.",
   "tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 24}, "save": {"outShape": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 432}, "save": {"wet": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave_surface", "kernel": "hw_surf_clip_f64",
                 "inputs": {"tris": "$tris", "eta": "$eta", "x": "$x", "y": "$y", "outShape": "$outShape",
                            "xG": {"x": 0, "y": 0, "z": 0}, "pivot": {"x": 0, "y": 0, "z": 0}, "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}}, "dims2": [9, 9]},
                 "out": {"out": "$wet"}},
   "expect": {"faultBits": 0}},
  {"note": "Slot 0 (first bottom triangle, fully wet): normal -z, centroid (-1/3, 1/6, -0.5), area 1 m^2.",
   "tool": "read_buffer", "arguments": {"id": "$wet", "element_offset": 0, "count": 18},
   "expect": {"values.11": -1,
              "values.12": {"approx": -0.3333333, "rel": 1e-6},
              "values.14": {"approx": -0.5, "rel": 1e-9},
              "values.15": {"approx": 1.0, "rel": 1e-9}}},
  {"note": "Slot 8 (first stern triangle, cut at the waterline): second vertex moved up to z = 0, area 0.125 m^2, transom mark 1.",
   "tool": "read_buffer", "arguments": {"id": "$wet", "element_offset": 144, "count": 18},
   "expect": {"values.5": {"approx": 0.0, "abs": 1e-12},
              "values.15": {"approx": 0.125, "rel": 1e-9},
              "values.17": 1}},

  {"note": "Hydrostatics about xG = origin.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_surface", "kernel": "hw_surf_hydrostatics_f64",
                 "inputs": {"wetTris": "$wet", "xG": {"x": 0, "y": 0, "z": 0}, "rho": 1000.0, "grav": 9.81}},
   "expect": {"faultBits": 0,
              "outputs.out.volume": {"approx": 1.0, "rel": 1e-9},
              "outputs.out.force.z": {"approx": 9810.0, "rel": 1e-9},
              "outputs.out.force.x": {"approx": 0.0, "abs": 1e-6},
              "outputs.out.wettedArea": {"approx": 5.0, "rel": 1e-9},
              "outputs.out.transomArea": {"approx": 0.5, "rel": 1e-9},
              "outputs.out.transomDepth": {"approx": 0.5, "rel": 1e-9},
              "outputs.out.greenWater": 0}},

  {"note": "Volume grid 9 x 9 x 5, depth 2 m. cutData comes from hullwave's assemble with an empty brick (no fine blocks, coarse SDF = 100 m everywhere), so every node below the top plane is water.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 5}, "save": {"sig": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$sig", "values": [-1, -0.75, -0.5, -0.25, 0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 405}, "save": {"gridShape": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 1}, "save": {"pool": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1}, "save": {"slots": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$slots", "values": [-1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 64}, "save": {"coarse": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$coarse", "values": [
    100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100,
    100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100,
    100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100,
    100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 8100}, "save": {"cut": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave", "kernel": "hw1_cutcell_assemble_f64",
                 "inputs": {"x": "$x", "y": "$y", "sig": "$sig", "eta": "$eta", "gridShape": "$gridShape",
                            "h": 2.0, "dims": [9, [9, 5]],
                            "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
                            "brickDims": {"nx": 2, "ny": 2, "nz": 2, "blockSize": 2, "bdx": 1, "bdy": 1, "bdz": 1,
                                          "cnx": 2, "cny": 2, "cnz": 2, "symAxis": -1},
                            "brickGeom": {"fineOrigin": {"x": 100, "y": 100, "z": 100}, "fineSpacing": {"x": 1, "y": 1, "z": 1},
                                          "coarseOrigin": {"x": -4, "y": -4, "z": -4}, "coarseSpacing": {"x": 8, "y": 8, "z": 8},
                                          "symValue": 0.0},
                            "pose": {"cg": {"x": 0, "y": 0, "z": 0}, "pivot": {"x": 0, "y": 0, "z": 0}, "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}}, "demihullOffset": 0.0}},
                 "out": {"out": "$cut"}},
   "expect": {"faultBits": 0}},

  {"note": "Stand-in for the Laplace solve: phi = 2 * x at every node (45 nodes per x plane) and on the surface.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 405}, "save": {"phi": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$phi", "values": [
    -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4,
    -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3,
    -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 81}, "save": {"phiS": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$phiS", "values": [
    -4, -4, -4, -4, -4, -4, -4, -4, -4,
    -3, -3, -3, -3, -3, -3, -3, -3, -3,
    -2, -2, -2, -2, -2, -2, -2, -2, -2,
    -1, -1, -1, -1, -1, -1, -1, -1, -1,
    0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 4]}},

  {"note": "Queries: one per wetted-triangle slot, 8 f64 each. The hull is fixed in a grid moving at 2 m/s, so uBody = 0.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 192}, "save": {"queries": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave_surface", "kernel": "hw_surf_wls_queries_f64",
                 "inputs": {"wetTris": "$wet", "uFrame": 2.0, "uBody": {"x": 0, "y": 0, "z": 0}, "omega": {"x": 0, "y": 0, "z": 0}, "xG": {"x": 0, "y": 0, "z": 0}},
                 "out": {"out": "$queries"}},
   "expect": {"faultBits": 0}},
  {"note": "Slot 12 (bow triangle): position (1, 1/6, -1/3), normal +x, gn = U * n.x = 2, active.",
   "tool": "read_buffer", "arguments": {"id": "$queries", "element_offset": 96, "count": 8},
   "expect": {"values.0": {"approx": 1.0, "rel": 1e-9}, "values.3": 1,
              "values.6": {"approx": 2.0, "rel": 1e-9}, "values.7": 1}},

  {"note": "WLS fit. rowShape and augShape are placeholders; results are 14 f64 per query.",
   "tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1}, "save": {"rowShape": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1}, "save": {"augShape": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 336}, "save": {"wls": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave_surface", "kernel": "hw_wls_eval_f64",
                 "inputs": {"queries": "$queries", "phi": "$phi", "cutData": "$cut", "eta": "$eta", "phiS": "$phiS",
                            "x": "$x", "y": "$y", "sig": "$sig", "rowShape": "$rowShape", "augShape": "$augShape",
                            "h": 2.0, "radiusFactor": 2.5,
                            "xG": {"x": 0, "y": 0, "z": 0}, "pivot": {"x": 0, "y": 0, "z": 0},
                            "quat": {"wx": {"re": 1, "im": 0}, "yz": {"re": 0, "im": 0}},
                            "demihullOffset": 0.0, "dims": [9, [9, 5]]},
                 "out": {"out": "$wls"}},
   "expect": {"faultBits": 0}},
  {"note": "Slot 0 (bottom triangle): phi = 2 * (-1/3), gradient (2, 0, 0), zero curvature, ok = 1 (reads as 5e-324).",
   "tool": "read_buffer", "arguments": {"id": "$wls", "element_offset": 0, "count": 14},
   "expect": {"values.0": {"approx": -0.6666667, "rel": 1e-6},
              "values.1": {"approx": 2.0, "rel": 1e-8},
              "values.3": {"approx": 0.0, "abs": 1e-8},
              "values.7": {"approx": 0.0, "abs": 1e-8},
              "values.13": 5e-324}},
  {"note": "Slot 1 is an unused slot (area 0): inactive query, all zeros, ok = 0.",
   "tool": "read_buffer", "arguments": {"id": "$wls", "element_offset": 14, "count": 14},
   "expect": {"values.1": 0, "values.13": 0}},

  {"note": "Steady force (usePsi0 = 0; psi0 buffers are zero placeholders), transom wet.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 405}, "save": {"psi0": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 81}, "save": {"psi0Top": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave_surface", "kernel": "hw_surf_forces_f64",
                 "inputs": {"wetTris": "$wet", "wlsRes": "$wls", "psi0": "$psi0", "psi0Top": "$psi0Top", "usePsi0": 0,
                            "cutData": "$cut", "eta": "$eta", "x": "$x", "y": "$y", "sig": "$sig",
                            "h": 2.0, "rho": 1000.0, "grav": 9.81, "uFrame": 2.0,
                            "transomDryFrac": 0.0, "transomSepFrac": 0.0, "xG": {"x": 0, "y": 0, "z": 0}, "dims": [9, [9, 5]]}},
   "expect": {"faultBits": 0,
              "outputs.out.force.z": {"approx": 13810.0, "rel": 1e-8},
              "outputs.out.fzHydro": {"approx": 9810.0, "rel": 1e-9},
              "outputs.out.force.x": {"approx": 0.0, "abs": 1e-6},
              "outputs.out.fxSteady": {"approx": 0.0, "abs": 1e-6}}},
  {"note": "Same flow with the transom fully dry: the bow's hydrostatic push is no longer balanced.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_surface", "kernel": "hw_surf_forces_f64",
                 "inputs": {"wetTris": "$wet", "wlsRes": "$wls", "psi0": "$psi0", "psi0Top": "$psi0Top", "usePsi0": 0,
                            "cutData": "$cut", "eta": "$eta", "x": "$x", "y": "$y", "sig": "$sig",
                            "h": 2.0, "rho": 1000.0, "grav": 9.81, "uFrame": 2.0,
                            "transomDryFrac": 1.0, "transomSepFrac": 0.0, "xG": {"x": 0, "y": 0, "z": 0}, "dims": [9, [9, 5]]}},
   "expect": {"faultBits": 0,
              "outputs.out.force.x": {"approx": -1226.25, "rel": 1e-8},
              "outputs.out.fxHydro": {"approx": -1226.25, "rel": 1e-8},
              "outputs.out.moment.y": {"approx": 408.75, "rel": 1e-8},
              "outputs.out.force.z": {"approx": 13810.0, "rel": 1e-8}}}
]
```

The example runs `hw_surf_clip_f64`, `hw_surf_hydrostatics_f64`, `hw_surf_wls_queries_f64`,
`hw_wls_eval_f64` and `hw_surf_forces_f64`, plus `hw1_cutcell_assemble_f64` from `hullwave`. It
does not run step 4: the potential is written by hand, and the grid's `cutData` comes from an empty
brick, so the grid does not contain the hull. (The fit only reads nodes on the water side of each
triangle's plane, which are all outside the box.) It also does not run the `_f32` twins or the
kernels of steps 8 and 9.

## Viewing results

- Forces against speed or time: collect `force.x`, `force.z` from each `hw_surf_forces_*` call and
  plot them with `open_view_plot(series=[...])`.
- Grid fields: `open_view_field(buffer=<phi>, dims=[nx, ny, nz], layout='xyz')` and
  `open_view_field(buffer=<eta>, dims=[nx, ny], layout='xyz')`; the layout argument is needed
  because these buffers have `z` (or `y`) fastest.
- `wetTris`, queries and WLS results are struct buffers. To inspect them, pre-allocate them as
  flat float buffers and use `read_buffer`, as the example does. `open_view_mesh` expects 9 floats
  per triangle in `f32`, which is not the 18-slot `wetTris` layout; to see the hull, view the mesh
  that the triangles were made from.

## Pitfalls

- **`outShape` must have exactly `2 * NT` entries.** It sets the output size. For the example box
  (wetted area 5 m^2), `NT` entries gave a wetted area of 2.4 and `3 * NT` gave 6.2, both with
  `faultBits = 0`.
- **`radiusFactor` below 2.5 can fail every fit.** On the example grid values of 1.0, 1.5 and 2.0
  gave `ok = 0` on all 14 queries (2.0 also failed on a grid twice as fine); 2.5 and 3.0 gave
  `ok = 1` on all. A failed fit is not an error: `faultBits` stays 0 and the result falls back to
  `gradPhi = gn * norm`. With every fit failed, `force.z` in the example came out as 9810 N
  instead of 13810 N.
- **Check the `ok` flags** (slot 13 of each result). A fit needs at least 17 usable nodes within
  a 7 x 7 x 7 node window on the water side of the query. With one cell of water between the
  box's sides and the grid's side walls (`y` from -1 to 1) the six fits on the side triangles
  failed; with two cells all succeeded. Keep at least two cells of water around the hull.
- **`uBody` excludes `uFrame` here.** Passing `(U, 0, 0)` as `uBody` together with `uFrame = U`
  doubles the forward speed in `gn`.
- **`flags` written as plain numbers.** Writing `1.0` or `2.0` in slot 12 does not set the deck or
  transom bits. Use the bit-pattern values listed under Conventions. With all flags 0 the transom
  fractions have no effect and `transomArea` is 0.
- **Unreadable struct outputs.** If `run_kernel` allocates `wetTris`, queries or WLS results
  itself, `read_buffer` refuses them. Pre-allocate flat float buffers (18, 8 and 14 slots per
  element) and pass them through `out`.
- **Hydrostatic pressure is measured from `z = 0`, not from the local surface.**
  `hw_surf_hydrostatics_*` integrates `rho * grav * z`, and `volume` is `force.z / (rho * grav)`.
  With `eta = 0.1` m everywhere the example box still reports 1.0 m^3 and 9810 N, although
  1.2 m^3 is under water (the wetted area does grow, to 5.6 m^2). In a wave the rest of the
  pressure comes from the velocity and `psi0` terms of `hw_surf_forces_*`.
- **The mesh and the brick must describe the same hull in the same pose.** The triangles are
  placed by `xG`, `pivot`, `quat` in `hw_surf_clip_*` (and passed to `hw_wls_eval_*` for its
  exact body-frame centreplane guard across 6-DOF sway, roll and yaw), and the SDF brick is placed
  by `pose` in `hw1_cutcell_assemble_*`. For a symmetric catamaran built from a single-demihull SDF
  brick with `pose.demihullOffset = s / 2`, mirror and shift the demihull mesh to `y = ±s / 2` in
  `tris` and pass the same `xG`, `pivot`, `quat` and `demihullOffset = s / 2` to `hw_wls_eval_*`.
  Nothing checks that they agree.
- **Stale inputs.** `wetTris` depends on `eta` and the pose; queries depend on `wetTris` and the
  velocities; WLS results depend on `phi`. Rerun steps 2, 5 and 6 whenever those change.
- **Top-plane values.** The solver returns 0 on the top plane of `phi`. The kernels here do not
  read it: they take surface values from `phiS` and `psi0Top`, so those must be supplied.
