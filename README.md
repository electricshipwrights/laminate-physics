# Laminate Physics — 3D Hydrodynamics & CFD Simulations Corpus

A corpus of **13** progressive 3D marine hydrodynamics, boundary-element, analytic & B-spline SDF geometry, immersed-boundary potential-flow, reverse-mode AD shape-optimization, Lattice–Boltzmann URANS & Large-Eddy Simulation (LES), two-phase Volume-of-Fluid (`interFoam`), and coupled 6-DOF vessel-in-waves seakeeping corpora (plus a shared [`stdlib/`](stdlib/)) written in **[Laminate v2 (`electricshipwrights/laminate`)](https://github.com/electricshipwrights/laminate)** — a typed functional GPU array & stencil language (`.lam` per-thread algebra + `.lay` multi-dispatch buffer/view stages, split-precision `F32`/`F64` Metal `df64`, in-memory `@grad` reverse-mode AD + `.solves` IFT, and `lam compile -target swift` Swift 6 bindings).

- **Solver Feature Matrix (capabilities, validation status & run times):** **[`docs/SOLVERS.md`](docs/SOLVERS.md)**
- **Literature & Analytic Hydrodynamic Validation Suite (M1):** **[`validation/README.md`](validation/README.md)** *(run via `python3 scripts/run_validation.py`)*
- **Website:** **[electricshipwrights.github.io/laminate-physics](https://electricshipwrights.github.io/laminate-physics/)** — [solver feature matrix](https://electricshipwrights.github.io/laminate-physics/solvers.html), [validation results](https://electricshipwrights.github.io/laminate-physics/validation.html) and an [interactive SDF brick explainer](https://electricshipwrights.github.io/laminate-physics/sdf-brick.html) (sources in [`docs/`](docs/))
- **Language & Compiler Toolchain (`lam`):** **[`electricshipwrights/laminate`](https://github.com/electricshipwrights/laminate)**

---

## Shared Physics Standard Library ([`stdlib/`](stdlib/))

All physics corpora share a modular `.lam` / `.lay` standard library imported via `import stdlib.<module>.*` (resolved through [`laminate.toml`](laminate.toml) with compile-time dead-code tree-shaking in `lam`):

| Module | Scope & Shared Primitives |
|---|---|
| [`stdlib/core.lam`](stdlib/core.lam) | Precision-polymorphic scalar math (`sq`, `clamp`, `clamp01`, `lerp`, `smooth5`, `harmMean`), `F32`/`F64`-accurate `lnPos` & `softplusMin`, and 3-reduction 8-term `atan2Of` (`< 5e-13` in `F64`) |
| [`stdlib/vec.lam`](stdlib/vec.lam) | 2D complex phasors (`Complex`, `cis`, `rotateCwBy`, `cexp`), 3D Euclidean vectors (`Vec3`), `3×3` tensors (`Mat3`), `SE(3)` unit quaternions (`Quat2x2`), and `ComplexPair` |
| [`stdlib/stencil3d.lay`](stdlib/stencil3d.lay) | Zero-DRAM 3D periodic & `Halo.Zero` `shift3d` neighbor-gather view combinators (`pullNbrPair`, `pullNbr6K`, `pullNbr6`, `pullNbrPairZero`, `pullNbr6Zero`) |
| [`stdlib/rootfind.lam`](stdlib/rootfind.lam) | Differentiable 12-step Pegasus bracketed root-finder (`PegasusBracket`) paired with Laminate v2 `x.solves(tol)` IFT reverse-mode AD |
| [`stdlib/waves.lam`](stdlib/waves.lam) | Linear/Havelock wave dispersion (`waveDisp`, `hollowTransfer`, `segPhasePair`, `havelockMode`), 2nd-order directional Stokes wave kinematics, and $C^\infty$-smooth `@grad`-differentiable Stokes/Airy wave-maker helpers (`waveVertProfileSmooth`, `waveAlphaSmooth`, `smoothSeaComp*`, `stokesWaveEvalSmooth`) |
| [`stdlib/panels.lam`](stdlib/panels.lam) + [`stdlib/panels.lay`](stdlib/panels.lay) | 9-point curved-quad (`Quad`) Gauss–Legendre quadrature (`quadGauss9`, `quadCoeffs5`), Froude free-surface reflections, and exact Katz–Plotkin 3D triangle/quad source & doublet potentials (`triSd`, `triC`, `quadSd`) |
| [`stdlib/turbulence.lam`](stdlib/turbulence.lam) | Spalart–Allmaras damping & 3D strain invariants (`saChiFv1`, `saEddyVisc`, `strainS2`, `egorovFsDamp`) plus scale-normalized Vreman (2004) & WALE (1999) algebraic SGS closures (`vremanRatio`, `vremanWaleSgs`) |
| [`stdlib/lbm.lam`](stdlib/lbm.lam) + [`stdlib/lbm.lay`](stdlib/lbm.lay) | 3D `D3Q19` Hermite macroscopic moments, equilibrium, regularized stress reconstruction, zero-DRAM 19-velocity `View` streaming (`streamC19Grid`), link bounce-back, and sponge relaxation |
| [`stdlib/vof.lam`](stdlib/vof.lam) + [`stdlib/vof.lay`](stdlib/vof.lay) | 833:1 air–water mixture EOS (`rhoOf`, `muOf`, `gzOf`), explicit-step projected face fluxes (`projectedFaceCourant`, `cicsamProjectedFlux`, `cicsamFaceFlux`), and shared 2-pass Zalesak-MULES `.lay` east-face flux plumbing (`mulesEastStencil4`, `mulesLimitersFromEw`/`mulesLimitersFromEast`, `mulesDivFromEw`/`mulesDivFromEast`, `cicsamMulesDivFrozen`) |
| [`stdlib/cutcell.lay`](stdlib/cutcell.lay) | Precision-polymorphic `[T: Float]` 3D `Halo.Zero` & periodic cut-cell operators, discrete typed BC tags (`BcFluid`..`BcDirichletInlet`) + $C^2$ sponge splitters (`cutSpongeWaveWeight`, `cutSpongeCalmWeight`), matrix-free Red–Black Gauss–Seidel & Exact-Galerkin 3D Geometric Multigrid V-Cycle preconditioners (`cutPoissonRbPrecond*`, `cutMgBuildLevel0*`, `cutMgCoarsen`, `cutMgVcycle3`, `cutMgVcycle4`, `cutPinClosedDomainPeriodic`), and cut-cell FVM/Poisson primitives (`cutFaceApertures`, `cutGradScale`, `cutFaceVel`, `cutLapFromAp`, `cutAdvectDiffCentralStep`, `cutAdvectUpwind`, `cutFaceMobility`, `cutFaceGz`, `cutFaceBuoyancy`, `cutPrghRhs`, `cutPoissonApply*`, `cutPoissonDiag`, `cutPrghVelCorrectView`) |
| [`stdlib/sdf_brick.lam`](stdlib/sdf_brick.lam) + [`stdlib/sdf_brick.lay`](stdlib/sdf_brick.lay) | $C^1$ quadratic B-spline 3D SDF brick & two-level sparse-fine/coarse sampling, `SE(3)` rigid pose & catamaran symmetry fold, $C^1$ smoothstep cut-cell $\chi(\phi)$, CSG smooth union, and analytical reverse-mode pullback |
| [`stdlib/sdf_foil.lam`](stdlib/sdf_foil.lam) + [`stdlib/sdf_foil.lay`](stdlib/sdf_foil.lay) | Analytic 2D H105 hydrofoil section SDF (`.solves` IFT `@grad` + primal `F32` helpers), 3D finite-span planform with OBB early-out, and hybrid two-level `SDFBrick` hull + analytic foil CSG composition |
| [`stdlib/rigid6dof.lam`](stdlib/rigid6dof.lam) + [`stdlib/rigid6dof.lay`](stdlib/rigid6dof.lay) | Precision-polymorphic `[T: Float]` 6-DOF symplectic Newton–Euler quaternion integrator with explicit gravitational weight `-m*g`, non-silent `limitHits` accounting, optional weak-coupling acceleration relaxation, soft horizontal mooring springs, 4th-order Taylor SO(3) exponential map, and per-DOF bitmask locking (`@grad`-differentiable) |
| [`stdlib/tests.lam`](stdlib/tests.lam) + [`stdlib/tests.lay`](stdlib/tests.lay) | 19 stdlib verification kernels (`std1`..`std19`, with `@grad` G4 central-FD gradient verification across 17 kernels) |

---

## Physics Corpora Overview

| Directory | `.lam` + `.lay` Modules | Checked Entrypoints | Physical Model & Highlights |
|---|---|---:|---|
| [`lam_hydro/`](lam_hydro/) | `hydrostatics.{lam,lay}` | `8` | 3D hull cross-section Green's theorem clipping, closed-form **M1** `(Volume, CB, BM_L)` (`@grad`), `x.solves` IFT 1-DOF sinkage AD (`@grad`), **M2** runtime-`[S]` `Solver.converge` 2-DOF sinkage-trim equilibrium (`m2_hull_equilibrium`, `@grad`), and 2-DOF free-trim $GZ$ stability curves |
| [`lam_kochin/`](lam_kochin/) | `kochin_core.{lam,lay}`, `kochin.{lam,lay}` | `5` | `F64` (Metal `df64`) 9-point Gauss–Legendre 3D panel quadrature, 2D `reduce2d` Kochin/Havelock wave-resistance spectrum (`@grad`), and 2D Kelvin free-surface ship wake (`@grad`) |
| [`lam_ad/`](lam_ad/) | `kochin_ad.{lam,lay}` | `6` | Zero-atomic 2D GPU transposed-reduction reverse-mode AD (`@grad`) from Havelock wave drag back to all 3D curved-quad mesh vertices (`kochinMeshRw`, `kochinCoeffsRw`, `kochinCoeffsRwF32`) |
| [`lam_froude/`](lam_froude/) | `froude.{lam,lay}` (`12`), `froude_stage1.{lam,lay}` (`6`) | `18` | 4-image & 1-image Katz–Plotkin quad source/doublet panel & trailing-wake influence kernels, `@grad` `.fwd`/`.bwd` Jacobians, shared-tape `bodyDual3`/`wakeDual3`, plus Stage-1 split far-field/near-field 4-image `Dual2` BEM assembly (`froude_stage1`) |
| [`lam_rankine/`](lam_rankine/) | `rankine.{lam,lay}` | `5` | **M2** Free-Surface Rankine BEM (`F64` / Metal `df64`): analytical `DualX` streamwise derivatives (`r1`), curvilinear 4-point Dawson upstream stencil + Rayleigh sponge (`r2`), coupled `(NB+NF)×(NB+NF)` `tabulate2d` + `Solver.luSolve` (`r3`), rigid-lid tare-subtracted wave resistance & waterline lip drag (`r4`), and coupled 2-DOF `Solver.converge` dynamic equilibrium (`r5`, all 5 `@grad`) |
| [`lam_wave_ib/`](lam_wave_ib/) | `wave_ib.{lam,lay}` | `4` | 3D stretched-grid cut-cell immersed-boundary potential flow driven by two-level `SDFBrick`, solved via preconditioned `Solver.bicgstab`, with wave-cut $R_W$, near-field pressure loads, `@grad` adjoint, and 2-DOF equilibrium |
| [`lam_sdf_brick/`](lam_sdf_brick/) | `sdf_brick_test.lay` (`9`), `sdf_raymarch.{lam,lay}` (`3` renderers) | `9` *(+3)* | $C^1$ quadratic B-spline SDF brick, CSG craft, and two-level sparse-fine/coarse verification + `@grad` tests (`sdf_brick_test.lay`), plus 3 GPU sphere-tracing / cut-cell / adjoint diagnostic renderers (`sdf_raymarch.lay`, not in `check_all.py`) |
| [`lam_sdf_foil/`](lam_sdf_foil/) | `sdf_foil_test.lay` | `9` | 2D/3D analytic H105 hydrofoil section, finite-span planform, and hybrid two-level `SDFBrick` hull + foil CSG SDF & `@grad` verification kernels |
| [`lam_urans/`](lam_urans/) | `urans.{lam,lay}` | `6` | 3D Hybrid Regularized `D3Q19` Lattice–Boltzmann + coupled 3D Spalart–Allmaras (1992, `SA-noft2`) vorticity-driven URANS at $Re = 10^6$ |
| [`lam_les/`](lam_les/) | `les.{lam,lay}` | `5` | 3D Hybrid Regularized `D3Q19` LBM + scale-normalized Vreman (2004) & WALE (1999) algebraic SGS LES |
| [`lam_vof/`](lam_vof/) | `vof3d.{lam,lay}` | `3` | 3D 2-pass Zalesak-MULES flux-limited Volume-of-Fluid with 3D Iso-Weller & CICSAM interface compression, plus `@grad` differentiable two-level evolution (`vof3_evolve_two_level_f64`) |
| [`lam_interfoam/`](lam_interfoam/) | `interfoam.{lam,lay}` | `10` | 3D 833:1 air–water `interFoam`-class free-surface solver (`p_rgh` balanced-force Pressure-Poisson via fixed Heavy-Ball Jacobi or 4-level Exact-Galerkin MG-PCG `if4_prgh_poisson_pcg` to `V1 <= 1e-6` + coupled frozen-flux `if5_vof_vel_step` 3D CICSAM-MULES + switchable SA-style URANS or Vreman 2004 SGS LES + 2nd-order Favre TVD-LW) |
| [`lam_seakeeping/`](lam_seakeeping/) | `seakeeping.{lam,lay}` | `17` | 3D 6-DOF two-phase vessel-in-waves VOF seakeeping solver with analytic `SE(3)`, two-level `SDFBrick`, & 3D H105 hydrofoil cut-cell apertures, coupled `sk5_vof_vel_step` VOF+projection, interior Brinkman FSI, 6-wrench Gauss–Green integration, 4-level MG-PCG (`sk4_prgh_poisson_pcg`), and unified in-kernel 6-DOF FSI (`sk_step_two_level_6dof_f64`, `@grad sk_evolve_two_level_fsi_f64`, `@grad sk_evolve_two_level_6dof_f64`) with 3-level Exact-Galerkin MG-PCG & $C^\infty$ VOF compression |

*Verification totals: `scripts/check_all.py` runs **16 corpora** (**15** fixture-verified suites: `stdlib/tests.lay` [`19`] + 14 `lam_*` suites [`105`] = **124** checked `kernel def` entrypoints, plus **1** compile-verified renderer suite `lam_sdf_brick/sdf_raymarch.lay` [`3`] = **127** total `kernel def` entrypoints across the repository).*

---

## Quickstart

### 1. Install the `lam` Compiler CLI

Install `lam` from **[`electricshipwrights/laminate`](https://github.com/electricshipwrights/laminate)** (requires Go 1.23+):

```bash
go install github.com/electricshipwrights/laminate/cmd/lam@latest
```

*(Alternatively, set `LAM_BIN=/path/to/lam` or place a compiled `lam` binary in the root of this repository.)*

### 2. Verify All 16 Corpora (`124` Fixture-Verified + `3` Compile-Verified `.lay` Entrypoints)

```bash
# Fast VM verification across all 16 corpora (124 fixture-verified + 3 compile-verified .lay entrypoints)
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
```

---

## Headline Results Summary

> **Provenance & freshness note:** Except where explicitly labeled as Laminate v2 (the `lam_les` v2 `96×48×48` timings below and the `2026-12-20` irregular-sea runs in `lam_seakeeping/RESULTS.md` §7–8), the checked-in `*_results.json` files and archived headline timings below come from **`2026-12-12`–`2026-12-13` under the archived Laminate v1 compiler/sources** on a fanless 2020 base Apple M1 laptop (`68.25 GB/s` unified DRAM bandwidth), before the v2 rewrite (`2026-12-16`) and subsequent `interfoam`/`seakeeping`/`vof` updates (`2026-12-21`). They have not yet been re-run end-to-end on the current v2 sources.

- **Archived v1 Kochin & reverse-mode AD (`lam_kochin`, `lam_ad`):** Archived `2026-12-12` M1 runs reported `1.80 ms` for 3D wave resistance + 2D Kelvin wakes and `10.10 ms` on Metal GPU (`105.3 ms` on 1-core C99, `10.4×` GPU speedup) for all `3,072` 3D mesh wave-drag vertex partials (cutting hull wave drag `-28.4%` at constant displacement in `lam_ad/opt_results.json`). Note that `bench_*.json` are input fixtures holding no timings, so those Laminate timing figures have **no checked-in timing JSON**, and historical speedup ratios cited against the external unbundled `Chine` Swift/MLX/`Dual3` codebase (`8.4×–25.2×` Kochin; `763×–1,512×` vs. `1,024`-pass forward-mode `Dual3`) also have **no reproduction script in this repo** for the `Chine` side.
- **Archived v1 `interFoam` 3D throughput & schedule caveats (`lam_interfoam`):** Archived runs recorded **`30.6–57.4 GB/s` (`45%–84%` of M1 DRAM bandwidth)** across `0.22M–1.11M`-cell DRAM-resident grids. Every checked-in two-phase JSON predates the current coupled `if5_vof_vel_step` / `sk5_vof_vel_step` schedule (`if2 → if3 → if4:K → if5_vof_vel_step` and `sk0 → sk2 → sk3 → sk4:18 → sk5_vof_vel_step`): `dambreak_results.json` (`60.43 MCUPS` / `1.03 GDUPS`, `17` dispatches/step) and `towing_results.json` (`17` dispatches/step; non-stationary `+3.11%` volume rise over `1.02 s`) were archived under an earlier `17`-dispatch pipeline, while `les_validation_results.json` (`4.46–5.09 ms/step`, `20.1–23.0 MCUPS` on `102k`) ran the previous `19`-dispatch pressure-before-VOF ordering.
- **3D `D3Q19` Hybrid Regularized LBM + Vreman/WALE LES (`lam_les`):** Runs at **`59.9–60.6 GB/s` (`87.7%–88.8%` logical M1 DRAM bandwidth, `245–249 MLUPS`, `0.89 ms/step` on `221k` cells with Laminate v2; `0.79 ms/step` / `280 MLUPS` / `68.4 GB/s` under archived v1)**.
  - *TGV ($Re = 1600$, archived v1 run):* On both `64³` and `128³`, **no-SGS HRR (`C = 0`) beats both explicit SGS models** (`0.00112` vs. `0.00167–0.00174` $E_k$ RMSE on `128³`; `0.00379` vs. `0.00594–0.00648` on `64³` vs. `256³`-equivalent spectral DNS). The `16.5×–17.1×` (`128³`) / `4.5×–4.9×` (`64³`) ratios are **only relative to the simplified 1-equation SA-URANS baseline (`urans.lam`, `0.02858` RMSE), which is not applicable to periodic decaying TGV**.
  - *Coarse-grid hydrofoil wake (`144×48×48`, archived v1 run):* Vreman/WALE LES keeps time-averaged wingtip vortex cores at or below the `2.0`-cell (`r_c / C ≤ 0.091`) grid floor across $2.0\text{–}3.5\thinspace C$ (`75×–88×` lower core $\nu_t$ than SA-URANS). **Important caveat:** on this coarse staircase bounce-back mesh ($C = 22$ cells, no wall functions), NACA 4415 lift at $\alpha = 8^\circ$ is severely under-predicted (`C_L ≈ 0.098` in LES, `0.296` in SA-URANS), so the tip-vortex and tandem downwash results (`-28.8%` to `-33.1%` stabilizer lift) are qualitative coarse-grid diagnostics rather than calibrated aerodynamic truth.
- **3D VOF interface sharpness, Stokes damping, & dam-break caveats (`lam_vof`, `lam_interfoam`, archived v1 runs):**
  - `lam_vof` achieves **`0.64`-cell** water–air interface thickness on $128^3 = 2.10\text{M}$ cells (`4.32%` $L_1$ error vs. `85.0%` Donor Upwind, $|\Delta V / V_0| \le 2.0 \times 10^{-6}$ under exact analytical solenoidal fluxes).
  - Switchable Vreman-LES (`if2_mom_les_predict`, `+9.1%–15.4%` GPU step time) cuts spurious free-surface $\nu_t$ `11.7×` and raises 3-period Stokes wave energy retention (`68.0% → 83.5%`), though **wave amplitude still damps to `78.9%` (SA) / `81.1%` (Vreman-LES) after 3 periods**.
  - *Dam-break & volume conservation:* All current two-phase scripts use the coupled `if5_vof_vel_step` schedule (`if2 → if3 → if4:K` [or `if4_prgh_poisson_pcg`] `→ if5_vof_vel_step`, verified `z_ref`-invariant to `~3e-6` in `F32` via `scripts/test_interfoam_p0_3.py`) combined with Patankar harmonic face viscosity, the `0.08 Δx²/Δt` explicit diffusive-CFL cap, and consistent no-slip wall shear (`scripts/test_interfoam_p1_3_5.py`). On the `102k` dam-break (`480` Metal steps, `dt = 1.5 ms`), **both** models pass `--max-vol-drift 0.02` with `0` clamp hits: **SA-Upwind** improves from `-19.0%` (archived `les_validation_results.json`) to **`-0.166%`** (Martin–Moyce RMSE **`0.0486`**) and **Vreman-LES** improves from `-0.237%` to **`-0.162%`** (RMSE **`0.353`**). Archived `573k`-cell **SPHERIC Test 2 / MARIN (Kleefsman et al., 2005)** runs (predating `if5_vof_vel_step`) tracked `H4` (`4.9–5.3 mm` RMSE), `H2` (`12.2–14.4 mm` RMSE), and `P1` peak (`9.74 kPa` LES / `9.21 kPa` SA vs. `9.76 kPa` 25 ms-averaged / `11.24 kPa` raw 1 kHz lab peak; `dV/V0 = -0.023%` SA / `-0.015%` LES).
- **Coupled 6-DOF 3D Vessel-in-Waves Seakeeping (`lam_seakeeping`, `2026-12-22` v2 motion-settled §2–6 + `2026-12-20` irregular seas §7–8):** Analytic `SE(3)` SDF smooth cut-cells eliminate `5.3×` binary-voxel heave-stiffness spikes (`[8,951, 12,675]` vs. `[5,886, 31,147] N/m`), recover $5.0^\circ$-roll metacentric stiffness $C_{44}$ to `-4.8%` (vs. `-22.0%` binary voxels), and cut spurious pitch/roll hydrostatic forces `3.3×–8.0×`; runs `14` coupled simulations on the `164k`-cell `3.2 m` 4-wall absorbing basin with unfiltered acceleration ($\gamma = 1.0$) and an adaptive $\le 2\%$ 3-period harmonic-motion settling gate (`32,962` steps / `725,164` GPU pipeline stages in `37.0 s` on Apple M4 Max, `1.12 ms/step`, `3,207 MDUPS`). **Comparison caveats:** head-wave and directional sweeps use the **Journée (1992) Wigley Hull IV geometry** compared against an **in-repo closed-form analytical strip-theory approximation** in `scripts/run_seakeeping_waves.py` (**no Journée experimental data is loaded**); across the four scored head-wave points ($\lambda/L \in \{1.00, 1.25, 1.50, 2.00\}$), settled heave RAO is `0.74` (with ~`±7%` timestep/domain numerical uncertainty, consistent with strip theory's `0.73` at $\lambda/L = 1.00$, after switching out of the resonant `1.6 m` narrow channel) and `7/8` heave/pitch RAOs fall within `15%` (pitch at $\lambda/L = 1.00$ is `0.905` vs. `0.785`), while short waves ($\lambda/L = 0.75$) still read `0.244` vs. `0.022` heave on the coarse `3.75`-cell draft mesh. Mean horizontal forces (added resistance / wave drift) and the fixed `3.5 s` calm drag tare are not convergence-gated and drift by `~1–2 N` over longer runs. Calm-water free roll decay gives $T_{n,\phi} = 1.436\text{ s}$ (`-4.5%` vs. `1.503 s` analytical estimate) and `1.77×` higher damping on the flared hard-chine V-hull ($\zeta_\phi = 0.0872$ vs. `0.0492`, cutting settled beam-sea Roll RAO `-35.3%`).
