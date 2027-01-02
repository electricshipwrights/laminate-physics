+++
title = "Hydrostatics & Hull CAD"
slug = "hydrostatics"
category = "Solvers"
summary = "Tier-0 closed-mesh SE(3) hydrostatics, free-trim GZ stability curves, native STEP/IGES/3DM CAD import, variational B-spline hull CAD, and direct GPU Newton SDF baking."
aliases = ["Hydrostatics", "lamx hydro", "Hull CAD", "lamx hull", "lamx cad"]
nav_order = 1

[infobox]
subtitle = "Tier 0 · Hydrostatics & CAD"
[[infobox.rows]]
label = "CLI commands"
value = "`lamx hydro`, `lamx hull`, `lamx cad`"
[[infobox.rows]]
label = "Backends"
value = "Apple Metal (`df64`), C99 `f64`, Pure Rust"
[[infobox.rows]]
label = "Geometry"
value = "Closed `.stl`, STEP/IGES/3DM, `.vbs.json`, [[SDFBrick]]"
[[infobox.rows]]
label = "Differentiable"
value = "Yes — [[Reverse-mode @grad]] (`hydro`, `hull_cad`, `hull_roll_opt`)"
[[infobox.rows]]
label = "Empirical Mean V"
value = "**{{scorecard.solver:hydro.mean_v}}** (n = {{scorecard.solver:hydro.emp_n}})"
[[infobox.rows]]
label = "Blind EFD Mean V"
value = "**{{scorecard.solver:hydro.blind_mean_v}}** (n = {{scorecard.solver:hydro.blind_n}})"
[[infobox.rows]]
label = "Empirical gates"
value = "{{scorecard.solver:hydro.gates}} met"
[[infobox.rows]]
label = "Sources"
value = "`lam_hydro/hydrostatics.lay`, `lam_cad/hull_cad.lay`, `crates/lam-cad`"
+++

**Hydrostatics & Hull CAD** is Laminate Physics's Tier-0 geometry and Archimedes equilibrium foundation (`lamx cad`, `lamx hull`, and `lamx hydro`). It imports real marine CAD files (STEP, IGES, Rhino 3DM), generates variational bicubic B-spline hulls with direct GPU Newton [[SDFBrick]] baking, computes mesh-exact 3D divergence-theorem hydrostatics, and sweeps free-trim righting-arm (`GZ`) curves in milliseconds.

## Closed-mesh SE(3) hydrostatics (`lamx hydro`)

`lam_hydro/hydrostatics.lay` integrates exact clipped-triangle buoyancy directly over arbitrary watertight triangle meshes (`MeshTri[F64]`) under full `SE(3)` rigid poses—supporting multihulls, catamarans, moonpools, and flared transom sterns without 2D station-slicing approximations:

- **`lamx hydro eval`:** Volume `V`, 3D center of buoyancy `CB`, wetted surface area `S_wet`, waterplane area `A_wp`, transverse/longitudinal metacentric radii `BM_T` and `BM_L`, and [[Reverse-mode @grad]] hydrostatic stiffness.
- **`lamx hydro eq` & `lamx hydro gz`:** Coupled 2-DOF damped-Newton free-trim equilibrium `(dz, trim)` and large-angle `GZ(φ)` righting-arm sweeps extracting initial `GM_T`, peak righting arm, and angle of vanishing stability.
- **`lamx hydro opt`:** Projected L-BFGS-B longitudinal beam optimization via [[Reverse-mode @grad]] to maximize `BM_L` at exact constant displaced volume.

<figure class="wiki-thumb">
  <video autoplay loop muted playsinline controls preload="metadata" width="640" height="360">
    <source src="video_hydro_heel.mp4" type="video/mp4">
  </video>
  <figcaption>Free-trim Archimedes heel sweep (0° to ±40°) on the Delft Sysser 01 sailing yacht [[SDFBrick]] (<em>L</em><sub>wl</sub> = 1.60 m, conserving displaced volume and LCB at every angle), raymarched on Metal GPU.</figcaption>
</figure>

## Native CAD import & variational B-spline hulls (`lamx cad`, `lamx hull`)

- **Native Rust CAD importer (`crates/lam-cad`, `lamx cad import`):** Zero-`unsafe` parser for ISO 10303-21 STEP (AP203/AP214/AP242), IGES, and Rhino 3DM trimmed NURBS B-Reps. Sews shells, heals outward normals, mirrors half-hulls (`--mirror-y`), and writes watertight binary `.stl` meshes ready for `lamx hydro` and `lamx sdf bake`.
- **Variational bicubic B-spline hull CAD (`lam_cad/hull_cad.lay`, `lamx hull solve`):** Solves `warped-planing`, `fading-chine`, `plumb-stem`, and [[Wigley Hull]] families in 11–16 ms, exports zero-tessellation χ = 2 AP214 NURBS STEP solids (`0.0 mm` chine seam error), and bakes two-level format-v2 [[SDFBrick]]s directly on Metal GPU via 2×2 safeguarded Newton footpoints (`371–449 ms` at `h = 30 mm`, `4.4e-7 m` parity) with exact Envelope-Theorem [[Reverse-mode @grad]] pullbacks.

<figure class="wiki-thumb">
  <video autoplay loop muted playsinline controls preload="metadata" poster="hull_cad_vbs_preview.png" width="640" height="360">
    <source src="video_hull_cad_vbs.mp4" type="video/mp4">
  </video>
  <figcaption>Warped hard-chine planing hull [[SDFBrick]] (<em>h</em> = 30 mm, 326,896 fine + 12,090 coarse exact B-spline Newton footpoints baked in 409 ms on Metal GPU via <code>hull_cad.lay</code> with zero mesh tessellation).</figcaption>
</figure>

<figure class="wiki-thumb">
  <img src="hull_cad_vbs_comparison.svg" alt="Body plan sections and side profiles for warped-planing, fading-chine, and plumb-stem variational B-spline hulls">
  <figcaption>Three canonical variational B-spline hull families solved in <code>hull_cad.lay</code>: full-length C<sup>0</sup> chine, smooth-to-sharp fading chine, and C<sup>2</sup> round-bilge keel tangency.</figcaption>
</figure>

## Verification and validation

Hydrostatics currently scores an empirical [[Mean V]] of **{{scorecard.solver:hydro.mean_v}}** across {{scorecard.solver:hydro.emp_n}} held-out [[Blind vs. Calibration Split|blind checks]] ({{scorecard.solver:hydro.gates}} gates met):

| Benchmark | V&V Class | Key result |
|---|---|---|
| Scribanti (1904) box barge `GZ(5°–25°)` (spec `H2`) | Code Verif. | Exact to rounding error (`2.4e-16`); exact `V`, `CB`, `BM_T`, `BM_L` |
| Analytical [[Wigley Hull]] (spec `H1`) | Code Verif. | `V` within `0.06%`, `z_CB` `0.015%`, `BM_L` `0.033%`, `A_wp` `0.016%` |
| 10 Southampton NPL hulls (Molland 1994) | Blind EFD | Block coefficient within `0.045%`, slenderness within `0.30%` |
| R/V Athena, Series 60, Fridsma A, DSYHS 01/16/19/20 | Blind EFD | Displaced volume within `0.01%–1.11%`; 30° heel conserves volume to `1.9e-16` |
| [[Hummingbird (NACRA F18)]] (`HB-1`) & ITTC S-175 | Cross-Code | `V` within `0.00%` (direct) / `0.04%` (S-175 vs Capytaine) |
| `hull_roll_opt.lay` (`@grad` hull + bilge-keel) | Code Verif. | Central FD match `3.35e-10`; raises ζ<sub>roll</sub> from `0.0224` → `0.0844` at `+0.20%` volume |

## See also

- [[Capability Matrix]] — geometry inputs, DOFs, and runtimes across all modes
- [[Strip Theory & Roll Co-Design]] — coupled bilge-keel roll damping optimization
- [[SDFBrick]] — how meshes and B-spline hulls become two-level signed-distance bricks
- [[CLI & Workflows (lamx)]] — full `hydro.*`, `hull.*`, and `cad.*` command reference
