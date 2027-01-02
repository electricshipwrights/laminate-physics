+++
title = "InterFoam VOF"
slug = "interfoam"
category = "Solvers"
summary = "Tier-3 two-phase viscous Navier-Stokes VOF solver using rectilinear stretched cut-cell grids, sharp GCIBM immersed boundaries, MYC-PLIC interface advection, and k-omega SST or Vreman LES turbulence."
aliases = ["interfoam", "lamx interfoam", "Two-Phase VOF", "VOF"]
nav_order = 6

[infobox]
subtitle = "Tier 3 · Two-Phase Viscous CFD"
[[infobox.rows]]
label = "CLI commands"
value = "`lamx interfoam tank`, `lamx foil viscous` (`lamx validate run dambreak`)"
[[infobox.rows]]
label = "Backends"
value = "Apple Metal GPU, C99 CPU"
[[infobox.rows]]
label = "Geometry"
value = "[[SDFBrick]], up to 4 analytic H105 foils"
[[infobox.rows]]
label = "Immersed boundary"
value = "Sharp fluid-side [[GCIBM]]"
[[infobox.rows]]
label = "Turbulence"
value = "Menter `k-ω SST` or Vreman LES"
[[infobox.rows]]
label = "Empirical Mean V"
value = "**{{scorecard.solver:interfoam.mean_v}}** (n = {{scorecard.solver:interfoam.emp_n}})"
[[infobox.rows]]
label = "Blind EFD Mean V"
value = "**{{scorecard.solver:interfoam.blind_mean_v}}** (n = {{scorecard.solver:interfoam.blind_n}})"
[[infobox.rows]]
label = "Empirical gates"
value = "{{scorecard.solver:interfoam.gates}} met"
[[infobox.rows]]
label = "Sources"
value = "`lam_interfoam/interfoam.lay`"
+++

**InterFoam VOF** (`lamx interfoam`) is Laminate Physics's Tier-3 two-phase incompressible viscous flow solver for fixed bodies, submerged and surface-piercing hydrofoils, breaking dam breaks, and transom stern wakes. Unlike [[HullWave]], it resolves air–water overturning, viscous boundary layers, vortex shedding, and slamming impact pressures.

For freely moving 6-DOF hulls in regular or irregular waves, the same core VOF, [[GCIBM]], and turbulence kernels extend into [[6-DOF Seakeeping]] (`lamx seakeeping tank`).

## Numerical architecture

All legacy uniform-grid, voxel, and Spalart–Allmaras paths have been retired; active `lamx interfoam` runs exclusively on rectilinear stretched cut-cell grids:

- **Interface capturing (MYC-PLIC):** Mixed Youngs–Centered piecewise-linear interface calculation with CFL-adaptive Strang sub-stepping (`1..8` pairs, stable unclipped to *Co*<sub>face</sub> ≤ 2.64) keeps mass conservation within `|dVol| ≤ 0.5%` up to `10–15 m/s`.
- **Immersed solid walls ([[GCIBM]]):** Sharp fluid-side Ghost-Cell Immersed Boundary Method queries an [[SDFBrick]] directly, paired with flow-parallel `if6` curvature wall-pressure reconstruction and Spalding smooth equilibrium wall functions.
- **Pressure–velocity coupling:** Geometric multigrid / MG-PCG Poisson solver on the stretched rectilinear grid with point-implicit momentum stabilization and an overflow velocity cap at `±2.5 Δx/Δt`.
- **Menter (2003) *k*–ω SST turbulence closure:** Uses exact published constants[^1], automatic wall functions, Larsen–Fuhrman (2018) irrotational wave-stability limiter (`λ₂ = 0.05`)[^2], and Egorov (2004) free-surface turbulence damping[^3].
- **Vreman (2004) LES closure:** Switchable subgrid-scale model for eddy-resolving wake studies.

## Validation summary

InterFoam VOF currently achieves an overall empirical [[Mean V]] of **{{scorecard.solver:interfoam.mean_v}}** across {{scorecard.solver:interfoam.emp_n}} checks (**{{scorecard.solver:interfoam.blind_mean_v}}** on {{scorecard.solver:interfoam.blind_n}} held-out blind checks; {{scorecard.solver:interfoam.gates}} gates met):

| Benchmark | Split | Key result |
|---|---|---|
| DARPA SUBOFF bare hull | Calibration / Dev | 6/6 speeds within `−0.4%` to `−7.7%` of EFD |
| Glasgow SWATH | Blind EFD | 16/16 checks within 15% resistance target |
| Transom stern suite (12 cases) | Mixed | 11/12 speeds meet target with `k-ω SST` |
| AMC NACA 0009 3D hydrofoil | Calibration / Dev | `C_D` within `−3.6%..+5.4%`, `C_M` within `3.3%` |
| [[MARIN Dam Break & LeVeque Swirl\|MARIN 3D dam break]] | Calibration / Dev | Wave probes `H4/H2` within `5.5–15 mm`; slamming peak `P1` `−7.8%..−13.6%` |
| KCS local wake field (`L5`) | Mixed | Local wake velocity profiles scored in `local_fields` (Mean V **{{scorecard.suite:local_fields.mean_v}}**) |

## Known limitations

- **Low-*F*<sub>n</sub> bluff tankers/containers:** On coarse `~246k`-cell stretched grids, very full hulls (`DTC`, `KVLCC2`) still over-predict viscous pressure drag due to limited near-wall resolution at the stern.
- **No direct `@grad`:** Unlike [[HullWave]], the two-phase VOF solver is forward-only; shape optimization typically runs in [[HullWave]] via [[Reverse-mode @grad]] and is then audited with `lamx interfoam` inside a single [[workflow.toml]].

## See also

- [[Stretched Grids & Tank Limits]] — rectilinear stretched grid design and open-water confinement checks
- [[MARIN Dam Break & LeVeque Swirl]] — MYC-PLIC advection and 3D dam-break slamming benchmarks
- [[Unified Hydrodynamic Architecture]] — shared `stdlib` turbulence, VOF, and multigrid layers

[^1]: {{manifest.model:menter_2003_sst.model}} (`{{manifest.model:menter_2003_sst.origin}}`): {{manifest.model:menter_2003_sst.citation}}
[^2]: {{manifest.model:larsen_fuhrman_2018_wave_limiter.model}} (`{{manifest.model:larsen_fuhrman_2018_wave_limiter.origin}}`): {{manifest.model:larsen_fuhrman_2018_wave_limiter.citation}}
[^3]: {{manifest.model:egorov_2004_fs_damping.model}} (`{{manifest.model:egorov_2004_fs_damping.origin}}`): {{manifest.model:egorov_2004_fs_damping.tuning}}
