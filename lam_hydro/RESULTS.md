# Laminate Hydrostatics — 3D Hull Geometry & 2-DOF Equilibrium (`lam_hydro/hydrostatics.{lam,lay}`)

> **Provenance & freshness note:** Current Laminate v2 source is `hydrostatics.lam` (`418` SLOC) + `hydrostatics.lay` (`211` SLOC) = **`629` non-blank, non-comment SLOC** (`8` checked entrypoints: `g1`–`g6`, `m1_hull_hydro_bml`, `m2_hull_equilibrium`). The compression and throughput tables below reflect the **archived Laminate v1 (`2026-12-12`)** implementation (`46` SLOC; note that `bench_4096.json` is an input fixture holding no timing records, so the `1.25 ms` / `81.12 ms` timings have no checked-in JSON record), while the Phase 2 `m2_hull_equilibrium` section describes the current Laminate v2 kernel.

## Language & Compiler Model (Laminate v2)
**[Laminate v2 (`electricshipwrights/laminate`)](https://github.com/electricshipwrights/laminate)** separates per-thread algebra (`.lam`) from multi-dispatch buffer/view stages (`.lay`):
1. **Unboxed Register Value Types**: Nested `case class` / tuple values (`(vol, cb)`, `Vec3`, `Complex`) lower to flat SSA `F32`/`F64`/`I32` registers with zero runtime heap allocation.
2. **Dense Buffers, Zero-Copy Views & Parallel Combinators**: `Buf` / `View` (`map`, `zip`, `fold`, `shift3d`), branchless `select`, differentiable `.solves` IFT root-finding, and `Solver.converge` fixed-point iteration compile directly to IEEE C99 (`-O3`), Apple Metal (`f32`/`df64`), and Swift 6 bindings.

## Archived Laminate v1 Compression Trajectory (`G1..G6`, `2026-12-12`)

| Milestone | Capability | Words | Dict | Entrypoints | **Compressed Total** | **Expanded Primitives** | **Comp / Expanded** | Mechanical Re-Pair |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **G1** | `g1_section_hydro` (branchless Green's edge-clamp) | 7 | 64 | 158 | **222** | 303 | `73.3%` (`1.4x`) | 219 |
| **G2** | `g2_hull_volume_cb` (3D station trapezoidal SOACs) | 14 | 231 | 84 | **315** | 858 | `36.7%` (`2.7x`) | 316 |
| **G3** | `g3_equilibrium_zwl` (1-DOF sinkage solver) | 18 | 339 | 94 | **433** | 1,595 | `27.1%` (`3.7x`) | 434 |
| **G4** | `g4_pitched_hull_cb` (3D heeled + pitched $\nabla, \mathbf{B}$) | 22 | 384 | 94 | **478** | 2,393 | `20.0%` (`5.0x`) | 478 |
| **G5** | `g5_batch_2dof_eq` (parallel 2-DOF Pegasus GPU sweep) | 35 | 658 | 89 | **747** | 13,442 | `5.6%` (`18.0x`) | 760 |
| **G6** | `g6_free_trim_stability` (full 2-DOF capsize summary) | **40** | **751** | **105** | **856** | **23,786** | **`3.6%` (`27.8x`)** | **865** |

## Throughput & Accuracy Benchmark (Coupled 2-DOF Free-Trim Equilibrium on 5-Station Chine Hull)

Evaluated across a 4,096-heel-angle capsize sweep (`0.0 .. 2.0 rad`, 200 timed GPU command-buffer dispatches = 819,200 coupled 2-DOF equilibrium solves):

| Engine | Implementation | Throughput (2-DOF Solves / sec) | Time per 4,096-Angle Curve | Speedup vs. Boxed Joy-Style List VM | Max Error vs. 64-bit Oracle |
| --- | --- | ---: | ---: | ---: | ---: |
| **Boxed Joy-Style List VM** | Interpreted boxed immutable lists (boxed immutable lists) | `45.6 / sec` | `89,820 ms` *(est)* | `1.0x` | `< 1e-9` (`f64`) |
| **Laminate C99 (`-O3`)** | Single-core compiled SSA (`lam check -all -backend both`) | `50,494 / sec` | `81.12 ms` | **`1,107x`** | `1.15e-6` (`f32`) |
| **Laminate Apple Metal GPU** | Parallel `.metal` compute shader on **Apple M1** | **`3,283,267 / sec`** | **`1.25 ms`** | **`72,000x`** | **`1.15e-6` (`f32`)** |

---

## Phase 2 (M2) Runtime-`[S]` Coupled Sinkage–Trim Equilibrium (`m2_hull_equilibrium`)

Added in `lam_hydro/hydrostatics.lay` (using Laminate v2 Phase 2 `Solver.converge` + Implicit Function Theorem `@grad`):

- **Runtime station count `[S]`**: Eliminates the fixed 9-station register padding of `g3`/`g5`/`g6`, accepting arbitrary runtime-sized hull offset tables (`S = 2, 3, 31, 101, ...`) with optional external hydrodynamic lift (`targetVol = (W - F_z_hydro) / (rho * g)`) and pitching moment (`mYExtVol = M_y / (rho * g)`).
- **Exact-waterplane damped iteration (`hydroEqStep`) + post-convergence Newton polish (`hydroEqNewtonPolish`)**: Inside `Solver.converge` (tolerance `1e-9`, cap `1000`), `integratePitchedHullAwpCs` packs exact telescoping waterplane breadth (`db = bC.re - aC.re`) into the unused lateral `my` slot of the 4-scalar fold, keeping `m2_hull_equilibrium.vjp` compact across both local `lam` (`8fe313d`) and CI (`c68f6de`) while measuring true `awp * invCt` at every iteration (with `0.7` heave relaxation and conservative pitch stiffness `0.16 * awpN * L^2 + vol*(cb.z - zG)`). This converges cleanly across wall-sided barges, light-draft V-wedges (`T = 0.60, 0.15, 0.05, 0.02, 0.01`, plus dry starts), steep-flare hulls, keel+box hulls with abrupt 100× waterplane widenings (`T = 1.20, 1.05, 1.02, 1.005`), tumblehome trapezoids, and end-loaded waterplanes. One post-convergence exact discrete trapezoidal 2×2 Newton polish step (`hydroEqNewtonPolish`) outside `Solver.converge` squares the `1e-9` residual to machine precision (`~1e-16` relative) while preserving exact IFT gradients.
- **Bracket & residual certification on `g5`/`g6`**: `solveZwlPitchedRotArr` and `equilibrium2DofArr` verify `isBracketed` on both volume (`[0, volTotal]`) and trim (`[-0.6, 0.6]`) brackets and certify final volume (`<= 1e-8` rel) and trim (`<= 1e-7 * L`) residuals, raising `FAULT_DOMAIN` (`0x2`) on impossible or unbracketed targets instead of silently returning unconverged values.
- **Verification**:
  - **4-backend parity (`lam check -all -backend all`)**: **8/8** kernels pass across VM, C99 (`-O3`), `c-emu`, and live Apple Silicon Metal GPU (`df64`), including `10/10` fixtures on `m2_hull_equilibrium` (catamaran demihull, rough-start / short low-CG regressions, and light-draft V-wedge regressions).
  - **Exhaustive G4 central-FD `@grad` (`lam check -all -grad -backend c`)**: **5/5** `@grad` kernels pass (`g1`, `g3`, `g4`, `m1`, `m2`), with `m2_hull_equilibrium` passing `10/10` fixtures (`coords = 160`, `med_rel = 7.08e-11`, `max_rel = 6.11e-06`, well below G4 gates `1e-5` / `1e-4`).
  - **Swift 6 Metal bindings**: `lam compile -target swift lam_hydro/hydrostatics.lay` emits standalone `HydrostaticsKernels.swift` + `LaminateRuntime.swift` + `hydrostatics.metal` (`878` shaders) and passes `swiftc -swift-version 6 -typecheck` with zero warnings or errors.
  - **P1-9 light-draft, abrupt-waterplane, & unbracketed-root suite (`scripts/test_hydro_p1_9.py`)**: verifies `m2_hull_equilibrium` convergence (`fault=0x0`, residuals `<= 2.39e-15`) across V-wedge drafts `0.60..0.01`, steep-flare, keel+box (`T = 1.20..1.005`, `0.50`, `0.05` from `z0 = 1.5` and `0.9`), tumblehome trapezoid, and end-loaded waterplane hulls, plus `g5`/`g6` bracketed convergence and `FAULT_DOMAIN` (`0x2`) on unbracketed target volumes / LCG.

---

## Performance Summary (`#27`)

| Metric / Benchmark | Before (`c352369`) | After (`perf/hydro-opt`) | Speedup / Delta |
|---|---:|---:|---:|
| Corpus `W_dyn_total` (`lam stats`, baseline fixtures) | `6,968,651.6` | `540,514.9` (`572,502.2` w/ +6 regressions) | **`12.9×` (`-92.2%`)** |
| `g5_batch_2dof_eq` `W_dyn` | `3,472,190.5` | `243,977.3` | **`14.2×`** |
| `g6_free_trim_stability` `W_dyn` / dispatches | `3,343,760.3` / `12` | `271,956.3` / `8` | **`12.3×` / `-33.3%`** |
| `m1_hull_hydro_bml` dispatches | `6` | `3` | **`2.0×` fewer** |
| `m2_hull_equilibrium` `W_dyn` / dispatches / DRAM | `120,216` / `191.0` / `42.0 KB` | `15,474` / `23.0` / `6.0 KB` | **`7.8×` / `8.3×` / `7.0×`** |
| `g5_batch_2dof_eq` (`H = 4,096`, F64 C99) | `1,424.59 ms` | `25.62 ms` | **`55.6×`** |
| `g5_batch_2dof_eq` (`H = 4,096`, Metal `df64` GPU) | `46.96 ms` (`49.03 ms` wall) | `2.97 ms` (`5.66 ms` wall) | **`15.8×` GPU (`8.7×` wall)** |
