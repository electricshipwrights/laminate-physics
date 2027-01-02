+++
title = "GCIBM"
slug = "gcibm"
category = "Methods & Formats"
summary = "Sharp fluid-side Ghost-Cell Immersed Boundary Method used by InterFoam VOF and 6-DOF Seakeeping to enforce no-slip and wall-function conditions directly on an SDFBrick."
aliases = ["Ghost-Cell Immersed Boundary Method", "gcibm", "Immersed Boundary"]
nav_order = 2

[infobox]
subtitle = "Sharp Immersed Boundary Method"
[[infobox.rows]]
label = "Used by"
value = "[[InterFoam VOF]], [[6-DOF Seakeeping]]"
[[infobox.rows]]
label = "Geometry input"
value = "[[SDFBrick]], analytic H105 foils"
[[infobox.rows]]
label = "Wall law"
value = "Spalding (1961) smooth equilibrium"
[[infobox.rows]]
label = "Calibration status"
value = "`{{manifest.model:gcibm_sdf_interface.origin}}`"
[[infobox.rows]]
label = "Sources"
value = "`lam_interfoam/interfoam.lam`, `lam_seakeeping/seakeeping.lam`"
+++

**GCIBM** (sharp fluid-side **Ghost-Cell Immersed Boundary Method**) is the wall-boundary discretization used across Laminate Physics's two-phase viscous solvers ([[InterFoam VOF]] and [[6-DOF Seakeeping]]). It replaces staircase voxel blocking with sub-cell signed-distance reconstruction directly on a rectilinear stretched Cartesian grid.

## How it works

At each cell adjacent to the solid surface (φ(**x**) = 0 queried from an [[SDFBrick]]), GCIBM locates the wall intersection along the surface normal **n̂** = ∇φ / |∇φ| and enforces fluid-side boundary conditions without requiring a body-fitted mesh:

1. **Sharp fluid-side band:** Immersion smoothing is kept tightly localized (`eps_sdf = 0.60 * dx`, `gamma_sdf = 1.0`) so thin hydrofoil trailing edges and sharp transom corners do not smear across multiple cells[^1].
2. **Flow-parallel `if6` curvature wall pressure:** Rather than assuming zero normal pressure gradient on curved bows and foil leading edges, the `if6FluidCurvWallP` kernel accounts for streamline curvature (`kPhi <= 0.36`, `phi <= 0.80 * dWall`, stagnation weight `0.75`), preventing spurious drag spikes on streamlined bodies such as DARPA SUBOFF and 3D NACA 0009 hydrofoils.
3. **Spalding smooth wall functions:** Tangential shear stress uses Spalding's (1961) equilibrium law of the wall (`kappa = 0.41`, `E = 9.8`)[^2], allowing high-Reynolds-number hulls to run on stretched grids without resolving *y*<sup>+</sup> ≈ 1 everywhere.
4. **CFL-adaptive VOF coupling:** Combined with MYC-PLIC Strang sub-stepping (`1..8` pairs) and a velocity overflow cap (`2.5 Δx/Δt`), GCIBM stays stable on high-speed planing and foiling cases up to `10–15 m/s`.

## Parameter provenance

Because GCIBM's immersion width and `if6` curvature limits were developed against NACA 0012/2412, AMC NACA 0009, DARPA SUBOFF, [[MARIN Dam Break & LeVeque Swirl|MARIN dam break]], Journée [[Wigley Hull|Wigley IV]], and [[Hummingbird (NACRA F18)]] cases, those datasets are permanently classified as **`calibration_dev`** in the [[Blind vs. Calibration Split|Calibration Manifest]]. Independent predictive accuracy of the frozen GCIBM parameters is evaluated separately on held-out **`blind_validation`** benchmarks (such as Glasgow SWATH, [[DTMB 5415]] roll decay, and KCS/ONRT seakeeping), contributing to [[InterFoam VOF]]'s blind [[Mean V]] of **{{scorecard.solver:interfoam.blind_mean_v}}**.

[^1]: {{manifest.model:gcibm_sdf_interface.model}} (`{{manifest.model:gcibm_sdf_interface.origin}}`): {{manifest.model:gcibm_sdf_interface.tuning}}
[^2]: {{manifest.model:spalding_1961_wall_law.model}} (`{{manifest.model:spalding_1961_wall_law.origin}}`): {{manifest.model:spalding_1961_wall_law.citation}}
