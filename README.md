# Laminate Physics — 3D Hydrodynamics & CFD Simulations Corpus

A corpus of ten progressive 3D marine hydrodynamics, boundary-element, reverse-mode AD shape-optimization, Lattice–Boltzmann URANS & Large-Eddy Simulation (LES), two-phase Volume-of-Fluid (`interFoam`), and coupled 6-DOF vessel-in-waves seakeeping simulations written in **[Laminate v2 (`electricshipwrights/laminate`)](https://github.com/electricshipwrights/laminate)** — a typed functional GPU array & stencil language (`.lam` per-thread algebra + `.lay` multi-dispatch buffer/view stages, split-precision `F32`/`F64` Metal `df64`, in-memory `@grad` reverse-mode AD + `solves` IFT, and `lam compile -target swift` Swift 6 bindings).

- **Plain-English Guide, Speed & Physics-Quality Scorecard:** **[`docs/CFD.md`](docs/CFD.md)**
- **Literature & Analytic Hydrodynamic Validation Suite (M1):** **[`validation/README.md`](validation/README.md)** *(run via `python3 scripts/run_validation.py`)*
- **Interactive GPU Showcase (WebGL 3D MARIN Dam-Break + Wake/VOF/URANS Visualizations):** **[`docs/index.html`](docs/index.html)** *(rebuilt via `python3 scripts/build_gh_pages.py`)*
- **Language & Compiler Toolchain (`lam`):** **[`electricshipwrights/laminate`](https://github.com/electricshipwrights/laminate)**

---

## Shared Physics Standard Library ([`stdlib/`](stdlib/))

All physics corpora share a modular `.lam` / `.lay` standard library imported via `import stdlib.<module>.*` (resolved through [`laminate.toml`](laminate.toml) with compile-time dead-code tree-shaking in `lam`):

| Module | Scope & Shared Primitives |
|---|---|
| [`stdlib/core.lam`](stdlib/core.lam) | Precision-polymorphic scalar math (`sq`, `clamp`, `clamp01`, `lerp`, `smooth5`, `harmMean`), `F32`/`F64`-accurate `lnPos` & `softplusMin`, and 3-reduction 8-term `atan2Of` (`< 5e-13` in `F64`) |
| [`stdlib/vec.lam`](stdlib/vec.lam) | 2D complex phasors (`Complex`, `cis`, `rotateCwBy`, `cexp`), 3D/4D vector algebra (`Vec3`, `Vec4`), `3×3` tensors (`Mat3`), `Quad`, and `ComplexPair` |
| [`stdlib/stencil3d.lay`](stdlib/stencil3d.lay) | Zero-DRAM 3D periodic & `Halo.Zero` `shift3d` neighbor-gather view combinators (`pullNbrPair`, `pullNbr6K`, `pullNbr6`, `pullNbrPairZero`, `pullNbr6Zero`) |
| [`stdlib/rootfind.lam`](stdlib/rootfind.lam) | Differentiable 12-step Pegasus bracketed root-finder (`PegasusBracket`) paired with Laminate v2 `x.solves(tol)` IFT reverse-mode AD |
| [`stdlib/waves.lam`](stdlib/waves.lam) | Linear/Havelock wave dispersion (`waveDisp`, `hollowTransfer`, `segPhasePair`, `havelockMode`, `kelvinPrepMode`), 2nd-order directional finite-depth Stokes wave kinematics, and $C^\infty$-smooth `@grad`-differentiable Stokes/Airy wave-maker helpers (`waveVertProfileSmooth`, `waveAlphaSmooth`, `smoothSeaComp*`, `stokesWaveEvalSmooth`) |
| [`stdlib/panels.lam`](stdlib/panels.lam) + [`stdlib/panels.lay`](stdlib/panels.lay) | 9-point curved-quad Gauss–Legendre quadrature (`quadGauss9`, `quadCoeffs5`), Froude free-surface reflections, and exact Katz–Plotkin 3D triangle/quad source & doublet potentials (`triSd`, `triC`, `quadSd`) |
| [`stdlib/turbulence.lam`](stdlib/turbulence.lam) | Spalart–Allmaras damping & 3D strain invariants (`saChiFv1`, `saEddyVisc`, `strainS2`, `egorovFsDamp`) plus scale-normalized Vreman (2004) & WALE (1999) algebraic SGS closures (`vremanRatio`, `vremanWaleSgs`) |
| [`stdlib/lbm.lam`](stdlib/lbm.lam) + [`stdlib/lbm.lay`](stdlib/lbm.lay) | 3D `D3Q19` Hermite macroscopic moments, equilibrium, regularized stress reconstruction, zero-DRAM 19-velocity `View` streaming (`streamC19Grid`), link bounce-back, and sponge relaxation |
| [`stdlib/vof.lam`](stdlib/vof.lam) + [`stdlib/vof.lay`](stdlib/vof.lay) | 833:1 air–water mixture EOS (`rhoOf`, `muOf`, `gzOf`), 3D CICSAM / Van Leer TVD & balanced-force Rhie–Chow face fluxes (`cicsamFaceFlux`, `cicsamRhieChowFlux`), and shared 2-pass Zalesak-MULES `.lay` east-face flux plumbing (`mulesEastStencil4`, `mulesLimitersFromEw`/`mulesLimitersFromEast`, `mulesDivFromEw`/`mulesDivFromEast`) |
| [`stdlib/cutcell.lay`](stdlib/cutcell.lay) | Precision-polymorphic `[T: Float]` 3D `Halo.Zero` & periodic cut-cell operators, discrete typed BC tags (`BcFluid`..`BcDirichletInlet`) + $C^2$ sponge splitters (`cutSpongeWaveWeight`, `cutSpongeCalmWeight`), matrix-free Red–Black Gauss–Seidel & Exact-Galerkin 3D Geometric Multigrid V-Cycle preconditioners (`cutPoissonRbPrecond*`, `cutMgBuildLevel0*`, `cutMgCoarsen`, `cutMgVcycle3`, `cutMgVcycle4`), and cut-cell FVM/Poisson primitives (`cutFaceApertures`, `cutGradScale`, `cutFaceVel`, `cutLapFromAp`, `cutAdvectDiffCentralStep`, `cutAdvectUpwind`, `cutFaceMobility`, `cutFaceGz`, `cutFaceBuoyancy`, `cutPrghRhs`, `cutPoissonApply*`, `cutPoissonDiag`, `cutPrghVelCorrectView`) |
| [`stdlib/tests.lam`](stdlib/tests.lam) + [`stdlib/tests.lay`](stdlib/tests.lay) | 8 stdlib verification kernels (`std1`..`std8`, with `@grad` G4 central-FD gradient verification across `std1`, `std2`, `std4`, `std5`, `std6`, `std7`) |

---

## Physics Corpora Overview

| Directory | `.lam` + `.lay` Modules | Entrypoints | Physical Model & Highlights |
|---|---|---:|---|
| [`lam_hydro/`](lam_hydro/) | `hydrostatics.{lam,lay}` | `8` | 3D hull cross-section Green's theorem clipping, closed-form **M1** `(Volume, CB, BM_L)` (`@grad`), `x.solves` IFT 1-DOF sinkage AD (`@grad`), **M2** runtime-`[S]` `Solver.converge` 2-DOF sinkage-trim equilibrium (`m2_hull_equilibrium`, `@grad`), and 2-DOF free-trim $GZ$ stability curves |
| [`lam_kochin/`](lam_kochin/) | `kochin_core.{lam,lay}`, `kochin.{lam,lay}` | `5` | `F64` (Metal `df64`) 9-point Gauss–Legendre 3D panel quadrature, 2D `reduce2d` Kochin/Havelock wave-resistance spectrum (`@grad`), and 2D Kelvin free-surface ship wake (`@grad`) |
| [`lam_ad/`](lam_ad/) | `kochin_ad.{lam,lay}` | `4` | Zero-atomic 2D GPU transposed-reduction reverse-mode AD (`@grad`, `0` lines of checked-in AD code) from Havelock wave drag back to all 3D curved-quad mesh vertices (`kochinMeshRw`) |
| [`lam_froude/`](lam_froude/) | `froude.{lam,lay}` | `12` | 4-image & 1-image Katz–Plotkin quadrilateral source/doublet panel & trailing-wake influence kernels, `@grad` `.fwd`/`.bwd` Jacobians, shared-tape `bodyDual3`/`wakeDual3` `Buf2D` assembly, and Swift 6 `FroudeKernels.swift` |
| [`lam_rankine/`](lam_rankine/) | `rankine.{lam,lay}` | `5` | **M2** Free-Surface Rankine BEM (`F64` / Metal `df64`): exact analytical `DualX` streamwise derivatives (`r1`), curvilinear 4-point Dawson upstream stencil + Rayleigh sponge (`r2`), coupled `(NB+NF)×(NB+NF)` `tabulate2d` + `Solver.luSolve` (`r3`), rigid-lid tare-subtracted wave resistance & waterline lip drag (`r4`), and coupled 2-DOF `Solver.converge` dynamic equilibrium (`r5`, all 5 `@grad` + Swift 6 `RankineKernels.swift`) |
| [`lam_urans/`](lam_urans/) | `urans.{lam,lay}` | `5` | 3D `D3Q19` Regularized Lattice–Boltzmann + coupled 3D Spalart–Allmaras eddy-viscosity URANS at $Re = 10^6$ |
| [`lam_les/`](lam_les/) | `les.{lam,lay}` | `5` | 3D Hybrid Regularized `D3Q19` LBM + scale-normalized Vreman (2004) & WALE (1999) algebraic SGS LES |
| [`lam_vof/`](lam_vof/) | `vof3d.{lam,lay}` | `2` | 3D 2-pass Zalesak-MULES flux-limited Volume-of-Fluid with 3D Iso-Weller & CICSAM interface compression |
| [`lam_interfoam/`](lam_interfoam/) | `interfoam.{lam,lay}` | `9` | 3D 833:1 air–water `interFoam`-class free-surface solver (`p_rgh` balanced-force Pressure-Poisson via fixed Heavy-Ball Jacobi or 4-level Exact-Galerkin MG-PCG `if4_prgh_poisson_pcg` to `V1 <= 1e-6` + 3D CICSAM-MULES + switchable SA-URANS or Vreman 2004 SGS LES + 2nd-order Favre TVD-LW) |
| [`lam_seakeeping/`](lam_seakeeping/) | `seakeeping.{lam,lay}` | `14` | 3D 6-DOF two-phase vessel-in-waves VOF seakeeping solver with analytic `SE(3)`, two-level `SDFBrick`, & 3D H105 hydrofoil cut-cell apertures, interior Brinkman FSI, 6-wrench Gauss–Green integration, 4-level MG-PCG (`sk4_prgh_poisson_pcg`), and `@grad` differentiable `sk_evolve_two_level_fsi_f64` with 3-level Exact-Galerkin MG-PCG |

---

## Quickstart

### 1. Install the `lam` Compiler CLI

Install `lam` from **[`electricshipwrights/laminate`](https://github.com/electricshipwrights/laminate)** (requires Go 1.23+):

```bash
go install github.com/electricshipwrights/laminate/cmd/lam@latest
```

*(Alternatively, set `LAM_BIN=/path/to/lam` or place a compiled `lam` binary in the root of this repository.)*

### 2. Verify All Ten Physics Corpora

```bash
# Fast VM verification across all 10 corpora (64 typed .lay entrypoints)
python3 scripts/check_all.py

# Dual-backend verification (VM vs. IEEE-compliant clang -O3 -ffp-contract=off C99)
python3 scripts/check_all.py --backend both

# Triple-backend verification on macOS with an Apple Silicon Metal GPU (VM vs. C99 vs. Metal f32/df64)
python3 scripts/check_all.py --backend all

# Exhaustive G4 central-FD gradient & VJP parity + Swift 6 Metal bindings compilation
python3 scripts/check_all.py --backend c --grad --target-swift

# Literature & closed-form analytic validation suites (M1 + M2 Rankine BEM / Equilibrium)
python3 scripts/run_validation.py
python3 scripts/validate_rankine_m2.py
```

### 3. Profile Cost Ledgers & Compile Swift 6 / Apple Metal Bindings

```bash
# Inspect static ledger (L_compute + L_plumbing) and dynamic ops/item (W_dyn)
lam stats -corpus lam_kochin/kochin.lay -problems lam_kochin/problems.json

# Compile @frozen Swift 6 structs, async/sync Metal encoders, and SHA-256 provenance headers (G1/C8)
lam compile -target swift lam_froude/froude.lay -out /tmp/froude_swift
lam compile -target swift lam_kochin/kochin.lay -out /tmp/kochin_swift
lam compile -target swift lam_hydro/hydrostatics.lay -out /tmp/hydro_swift
lam compile -target swift lam_rankine/rankine.lay -out /tmp/rankine_swift

# Rebuild the interactive HTML showcase (docs/index.html)
python3 scripts/build_gh_pages.py
```

---

## Headline Results Summary ([Full Scorecard & Analysis → `docs/CFD.md`](docs/CFD.md))

Benchmarked on a fanless 2020 base Apple M1 laptop (`68.25 GB/s` unified DRAM bandwidth):

- **`8.4×–25.2×` faster** 3D wave resistance & 2D Kelvin wakes than the external `Chine` Swift + GCD + Apple MLX reference (`1.80 ms` vs. `18.95 ms`).
- **`10.10 ms` 3D mesh wave-drag gradients** across all `3,072` vertex partials (`0` manual AD lines, cutting hull wave drag **`-28.4%`** at constant displacement; **`10.4×` faster** than 1-core C99 reverse AD at `105.3 ms`, and **`763×–1,512×` faster** than `1,024`-pass 8-core CPU forward-mode `Dual3` AD).
- **`30.6–57.4 GB/s` (`45%–84%` of M1 DRAM bandwidth)** effective logical buffer throughput across `0.22M–1.11M`-cell 3D DRAM-resident grids (and **`60.43M` full 17-stage cell time-steps/sec = `1.03 billion` sub-kernel cell dispatches/sec** on the cache-assisted `102k`-cell dam-break grid).
- **`59.9–60.6 GB/s` (`87.7%–88.8%` logical M1 DRAM bandwidth, `245–249 MLUPS`, `0.89 ms/step` on `221k` cells with Laminate v2; `0.79 ms/step` / `280 MLUPS` / `68.4 GB/s` under the archived v1 compiler)** single-phase 3D `D3Q19` Hybrid Regularized LBM + Vreman/WALE LES (`lam_les`), cutting same-grid $Re = 1600$ **3D Taylor–Green Vortex** kinetic-energy RMSE vs. `256³`-equivalent spectral DNS by **`16.5×–17.1×` on `128³`** (`0.00167–0.00174` vs. `0.02858` in `128³` SA-URANS; `4.5×–4.9×` on `64³`, and `25.6×` under no-SGS HRR on smooth periodic `128³`) and keeping time-averaged hydrofoil wingtip vortex cores at or below the `2.0`-cell (`r_c / C ≤ 0.091`) grid floor across $2.0\text{–}3.5\thinspace C$ (**`≥ 2.8×–3.6×` tighter** than SA-URANS's `0.256–0.324 C`, `75×–88×` lower core eddy viscosity) to isolate Betz inward vortex roll-up ($2\lvert y_c - y_{\text{mid}}\rvert/b \to 0.62\text{–}0.75$, `-28.8%` to `-33.1%` time-averaged tandem stabilizer lift) for `Chine` calibration.
- **`0.64`-cell** water–air interface sharpness on $128^3 = 2.10\text{M}$ cells (`19.7×` lower $L_1$ shape error than Donor Upwind), **`11.7×` lower spurious free-surface eddy viscosity** (`83.5%` vs. `68.0%` 3-period Stokes wave energy retention) under switchable Vreman (2004) LES (`@if2_mom_les_predict`, `+9.1%–15.4%` GPU step time), and agreement with **Martin & Moyce (1952)** surge-front kinematics and the official 1,000 Hz **SPHERIC Test 2 / MARIN (Kleefsman et al., 2005)** wave-tank gauges (`4.9–5.3 mm` RMSE on reservoir probe `H4`, `12.2–14.4 mm` RMSE on upstream probe `H2`, and **`9.74 kPa` Vreman-LES / `9.21 kPa` SA** simulated `P1` impact peak vs. `9.76 kPa` 25 ms-averaged / `11.24 kPa` raw 1 kHz lab peak).
- **Coupled 6-DOF 3D Vessel-in-Waves Seakeeping & Analytic `SE(3)` SDF Smooth Cut-Cells (`lam_seakeeping`):** Eliminates `5.3×` binary voxel staircase heave-stiffness spikes (`[8,951, 12,675] N/m` vs. `[5,886, 31,147] N/m`), recovers `5.0°`-roll metacentric stiffness $C_{44}$ to **`-4.8%`** (`131.98` vs. exact `138.70 N·m/rad`, vs. `-22.0%` binary voxel error), and cuts spurious pitch/roll hydrostatic forces **`3.3×–8.0×`**; runs `15` coupled 2-DOF + 6-DOF wave-tank & wide-basin simulations (`343,174` 3D Metal dispatches at **`277.1–282.1 MDUPS`**, `9.81 ms/step` at `102k` cells and `15.10 ms/step` at `164k` cells, **`12.5×` 1-core C99**), validating **Journée (1992) Wigley Hull IV** head-wave RAOs (`1.0%–7.9%` vs. STF), **calm-water free roll decay** ($T_{n,\phi} = 1.476\text{ s}$ vs. `1.503 s` analytical, **`1.91×` higher roll damping** $\zeta_\phi = 0.0818$ on the equal-displacement flared hard-chine V-hull), and **unlocked 6-DOF oblique & beam-wave RAOs** ($\beta = 180^\circ, 135^\circ, 90^\circ$, where the flared hard-chine hull cuts beam-sea resonant Roll RAO **`-61.6%`** and head-wave added drag **`-44.3%`**).
