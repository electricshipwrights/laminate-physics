+++
title = "Single-Phase LES"
slug = "les"
category = "Solvers"
summary = "Tier-2 single-phase 3D D3Q19 Hybrid Recursive Regularized Lattice-Boltzmann Large-Eddy Simulation solver with Vreman and WALE subgrid-scale closures for turbulent wakes and vortex decay."
aliases = ["LES", "lamx les", "Taylor-Green Vortex", "LBM"]
nav_order = 5

[infobox]
subtitle = "Tier 2 · Single-Phase Lattice-Boltzmann LES"
[[infobox.rows]]
label = "CLI commands"
value = "`lamx les wake` (validation: `lamx validate run les_tgv`)"
[[infobox.rows]]
label = "Backends"
value = "Apple Metal GPU, C99 CPU"
[[infobox.rows]]
label = "Discretization"
value = "D3Q19 HRR LBM + Vreman / WALE SGS"
[[infobox.rows]]
label = "Geometry"
value = "[[SDFBrick]], analytic 3D hydrofoils"
[[infobox.rows]]
label = "Typical runtime"
value = "~0.5 s GPU (`les.wake`)"
[[infobox.rows]]
label = "V&V status"
value = "Code & Solution Verif. (`les_tgv` DNS + 3-grid GCI); no foil EFD yet"
[[infobox.rows]]
label = "Sources"
value = "`lam_les/les.lay`, `stdlib/lbm.lam`"
+++

**Single-Phase LES** (`lamx les`) is Laminate Physics's Tier-2 eddy-resolving incompressible viscous solver for submerged wakes and turbulent vortex decay without a free surface. It implements a 3D `D3Q19` Hybrid Recursive Regularized (HRR) Lattice-Boltzmann Method (`σ_hrr = 0.98`) with switchable **Vreman (2004)** and **WALE (Nicoud & Ducros 1999)** subgrid-scale eddy-viscosity closures (`stdlib/turbulence.lam`)[^1].

## Commands and capabilities

- **`lamx les wake`:** Simulates 3D turbulent wakes behind a format-v2 [[SDFBrick]] hull or analytic 3D hydrofoils using Bouzidi interpolated bounce-back and a passive Spalding wall-law Navier-slip cap.
- **`lamx validate run les_tgv`:** Runs the 3D periodic Taylor–Green vortex DNS verification benchmark at *Re* = 1,600 with Vreman or WALE SGS.

<figure class="wiki-thumb">
  <video autoplay loop muted playsinline controls preload="metadata" width="640" height="360">
    <source src="video_les_tgv.mp4" type="video/mp4">
  </video>
  <figcaption>Volumetrically raymarched live Metal GPU solve of 3D Taylor–Green vortex breakdown (64<sup>3</sup>, <em>Re</em> = 1,600, Vreman LES): vortex tubes roll up, stretch, shatter into fine eddies at peak dissipation (<em>t</em>* ≈ 9), and decay.</figcaption>
</figure>

## Verification summary & candid caveats

Single-phase LES is currently verified against spectral DNS and formal 3-grid convergence, with honest limitations documented in the [[Capability Matrix]]:

| Check | V&V Class | Result |
|---|---|---|
| 128<sup>3</sup> Taylor–Green Vortex kinetic energy vs 256<sup>3</sup> spectral DNS (spec `les_tgv`) | Code Verif. | `1.4%` error (Vreman, GCI `±0.038`), `1.3%` (WALE, GCI `±0.034`) — target `≤ 2%` |
| 128<sup>3</sup> TGV peak dissipation vs DNS (spec `les_tgv`) | Code Verif. | `8.8%` low (Vreman), `8.5%` low (WALE) — target `≤ 10%` |
| 3-grid TGV solution verification (`16³ → 32³ → 64³`, *t*\* = 2.01) | Solution Verif. | *E*<sub>k</sub> within `−0.2%` (observed order `p̃ = 2.14`, Roache GCI `±0.41%`); enstrophy `−2.8%` (`p̃ = 1.35`) |
| Tandem-foil downwash trend (`les_tandem`) | Code Verif. | Captures rear-foil lift reduction (`−29%` to `−33%`) |
| SDF + Spalding wall-law foil check (`lbm_sdf`) | Code Verif. | Passive Spalding slip cap restores positive 2× H105 drag (`C_L = 0.167`, `C_D = 0.0225`, `L/D = 7.44`) |

**Current limitations:**
- At 128<sup>3</sup> on TGV, explicit HRR numerical dissipation already mimics subgrid drain, so enabling Vreman/WALE slightly increases energy error relative to model-off LBM.
- Coarse staircase bounce-back under-predicts absolute foil `C_L`, and the newer SDF + Spalding kernel is not yet wind-tunnel calibrated. For calibrated 3D hydrofoil polars or any free-surface problem, use [[InterFoam VOF]] (`lamx foil viscous` or `op = "sweep"` over `foil.viscous`).

## See also

- [[InterFoam VOF]] — two-phase viscous solver with calibrated 3D hydrofoil polars
- [[Verification & Validation]] — `les_tgv` strong-sense spec and Roache GCI methodology
- [[Blind vs. Calibration Split]] — Vreman/WALE & Spalding wall-law parameter ledger

[^1]: {{manifest.model:vreman_wale_sgs.model}} (`{{manifest.model:vreman_wale_sgs.origin}}`): {{manifest.model:vreman_wale_sgs.citation}}
