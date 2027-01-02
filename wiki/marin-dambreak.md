+++
title = "MARIN Dam Break & LeVeque Swirl"
slug = "marin-dambreak"
category = "Benchmarks"
summary = "Core two-phase free-surface verification and slamming benchmarks: LeVeque (1996) 3D swirling sphere MYC-PLIC advection (spec vof_swirl) and MARIN SPHERIC Test 2 3D dam break impact."
aliases = ["MARIN Dam Break", "LeVeque Swirl", "SPHERIC Test 2", "vof_swirl"]
nav_order = 5

[infobox]
subtitle = "VOF Interface & Slamming Benchmarks"
[[infobox.rows]]
label = "Advection verif."
value = "LeVeque (1996) 3D swirl (`vof_swirl`, `0.41% L1`, `p = 2.03`)"
[[infobox.rows]]
label = "Slamming EFD"
value = "MARIN SPHERIC Test 2 (`3.22 m` tank, box obstacle)"
[[infobox.rows]]
label = "Split status"
value = "Code Verif. (`vof_swirl`) & Calibration/Dev (MARIN)"
[[infobox.rows]]
label = "Solvers tested"
value = "`lam_vof`, [[InterFoam VOF]] (`lamx validate run dambreak`)"
[[infobox.rows]]
label = "Runners"
value = "`lamx validate run vof_swirl`, `lamx validate run dambreak`"
+++

**LeVeque (1996) 3D Swirl** and **MARIN SPHERIC Test 2** are the two foundational interface-capturing and violent free-surface benchmarks for Laminate Physics's two-phase VOF stack (`stdlib/vof.lam` and [[InterFoam VOF]]).

## LeVeque (1996) 3D swirling sphere (`vof_swirl`)

Before coupling VOF to Navier–Stokes momentum and pressure, `lam_vof` verifies pure geometric 3D MYC-PLIC interface advection against LeVeque's time-reversible 3D deformation velocity field on 128<sup>3</sup> cells (frozen strong-sense spec `vof_swirl` in `validation/verification/specs.json`):

- A sphere is stretched into a thin spiral sheet by a 3D swirling shear flow and reversed back to *t* = *T* to measure exact shape recovery.
- **Result:** Geometric 3D MYC-PLIC recovers the sphere to **`0.41%` *L*<sub>1</sub> volume error** with observed second-order spatial convergence **`p̃ = 2.03`** across 3-grid refinement (`3/3` analytic checks + `1/1` GCI check met).

<figure class="wiki-thumb">
  <img src="vof_swirl_128.png" alt="128-cubed 3D LeVeque swirling sphere MYC-PLIC interface advection test">
  <figcaption>LeVeque (1996) 3D swirling sphere verification at 128<sup>3</sup> showing thin-sheet stretching and exact time-reversed recovery with geometric MYC-PLIC (0.41% <em>L</em><sub>1</sub> error).</figcaption>
</figure>

## MARIN SPHERIC Test 2 (3D dam break impact)

MARIN SPHERIC Test 2 releases a 0.55 m column of water inside a 3.22 m tank into a rigid box obstacle instrumented with free-surface height probes (`H2`, `H4`) and slamming impact pressure transducers (`P1`).

- **Two-phase solver:** [[InterFoam VOF]] solves the 3D breaking wave impact using Geometric MYC-PLIC, Vreman LES, and 5-level MG / 8-level MG-PCG pressure projection.
- **Fine-grid impact agreement:** On the full MARIN SPHERIC Test 2 run through box impact, free-surface wave probes `H4` and `H2` track MARIN experiments within **`5.5–15 mm`**, and the primary slamming impact peak `P1` lands within **`−7.8%` to `−13.6%`**.
- **Fast native regression check:** `lamx validate run dambreak --bench-gpu` runs a compact 3D MYC-PLIC dam-break bore-collapse, VOF mass-conservation, falling-block gravity-momentum, and CPU/Metal parity suite (see [[CLI & Workflows (lamx)]] for `lamx validate`).

<figure class="wiki-thumb">
  <video autoplay loop muted playsinline controls preload="metadata" width="640" height="360">
    <source src="video_interfoam_dambreak.mp4" type="video/mp4">
  </video>
  <figcaption>Live 3D MARIN SPHERIC Test 2 dam break solved by [[InterFoam VOF]] (MYC-PLIC + Vreman LES + MG-PCG) showing bore run-up, impact on the instrumented box, and overturning splash.</figcaption>
</figure>

## See also

- [[InterFoam VOF]] — two-phase viscous solver architecture & validation table
- [[Stretched Grids & Tank Limits]] — why confined wall experiments use `allow_confined`
- [[Verification & Validation]] — frozen strong-sense verification specs (`specs.json`)
