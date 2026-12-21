# Laminate (Parallel Array SOACs + Apple Metal Compiler) — Results (`lam_hydro/hydrostatics.lam`, 46 SLOC / 876 Tokens)

## Language & Compiler Model
To eliminate heap-allocated `cons`/`uncons` lists while preserving zero-overhead concatenative AST compression, **Laminate** (`./lam`, [`pkg/lam`](../pkg/lam)) splits composite data into:
1. **Unboxed Compile-Time Register Pairs (`pair` / `unpair`)**: Arbitrary nested tuples (`(y, z)`, `(area, (my, mz))`, `(vol, (xb, (yb, zb)))`) manipulate symbolic pairs at compile time and lower to flat SSA `float` / `int` / `bool` registers with **zero runtime instructions or memory allocation**.
2. **Dense Homogeneous Tensors + Parallel SOACs**: `map`, `zip`, `reduce` (isolated parallel sub-stacks + `curry` lexical capture), zero-copy index views (`rotate`, `slice`, `at`, `length`), branchless `select`, and fixed-count loops written as a `reduce` over `N iota`.
3. **Symbolic Pull-Array Compiler**: Top-level `map` compiles directly to an Apple Metal compute grid (`uint gid [[thread_position_in_grid]]`); inner `rotate`/`slice`/`map`/`zip`/`reduce` chains fuse into register loops (`generated_2dof.metal`).

## Compression Trajectory (`M1..M6` in `hydrostatics.lam`)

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
| **Laminate C99 (`-O3`)** | Single-core compiled SSA (`kernel.c`, `./lam check -all -backend both`) | `50,494 / sec` | `81.12 ms` | **`1,107x`** | `1.15e-6` (`f32`) |
| **Laminate Apple Metal GPU** | Parallel `.metal` compute shader on **Apple M1** | **`3,283,267 / sec`** | **`1.25 ms`** | **`72,000x`** | **`1.15e-6` (`f32`)** |

---

## Phase 2 (M2) Runtime-`[S]` Coupled Sinkage–Trim Equilibrium (`m2_hull_equilibrium`)

Added in `lam_hydro/hydrostatics.lay` (using Laminate v2 Phase 2 `Solver.converge` + Implicit Function Theorem `@grad`):

- **Runtime station count `[S]`**: Eliminates the fixed 9-station register padding of `g3`/`g5`/`g6`, accepting arbitrary runtime-sized hull offset tables (`S = 2, 3, 31, 101, ...`) with optional external hydrodynamic lift (`targetVol = (W - F_z_hydro) / (rho * g)`) and pitching moment (`mYExtVol = M_y / (rho * g)`).
- **Scale-invariant contraction (`hydroEqFixedPointStep`)**: Upper-bound waterplane stiffness `(awpScale = 2 * halfBeam * L, iLScale = 0.14 * awpScale * L^2)` with `0.5` relaxation converges monotonically to `1e-13` relative residual from 2-station barges down to fine 31-station towing-tank models (**R/V Athena 5365**: `(8.15e-14, 2.16e-14)` residual in `98 ms`; **Series 64 Model 5s**: exact coupled dynamic sinkage-trim balance).
- **Verification**:
  - **4-backend parity (`lam check -all -backend all`)**: **8/8** kernels pass across VM, C99 (`-O3`), `c-emu`, and live Apple Silicon Metal GPU (`df64`), including a laterally offset catamaran demihull fixture (`y` centered at `1.5 m`, `0.1 m` half-beam) with nonzero external pitching moment.
  - **Exhaustive G4 central-FD `@grad`**: **5/5** `@grad` kernels pass (`g1`, `g3`, `g4`, `m1`, `m2`), with `m2_hull_equilibrium` passing 4/4 fixtures (`coords = 58`, `med_rel = 3.09e-12`, `max_rel = 1.39e-06`, well below G4 gates `1e-5` / `1e-4`).
  - **Swift 6 Metal bindings**: `lam compile -target swift lam_hydro/hydrostatics.lay` emits standalone `HydrostaticsKernels.swift` + `hydrostatics.metal` (`655` shaders) and passes `swiftc -swift-version 6 -typecheck` with zero warnings or errors.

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
