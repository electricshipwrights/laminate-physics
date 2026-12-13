# Head-to-Head Benchmark: External `Chine` (Swift / GCD / MLX-Metal) vs. `Laminate` (Concatenative SOACs -> C99 & Metal)

## 1. Selected Subsystem: 3D Kochin Free-Surface Wave-Resistance & 2D Kelvin Ship-Wake Engine

*(Note: `Chine` is an external Swift + GCD + Apple MLX hydrodynamics codebase measured on the same Apple M1 machine and is not bundled in this repository; `lam_kochin/chine_fixture.json` captures the shared 3D craft mesh and reference fixtures.)*

From `Chine` (`Sources/ChineKernels/Kochin.swift` + `Sources/ChineKernels/MetalPanelKernels.swift`), we selected the **3D Kochin Free-Surface Wave-Resistance & 2D Kelvin Ship-Wake Subsystem** — a potential-flow hydrodynamics pipeline combining 3D curved surface differential geometry, removable-singularity complex Fourier–Laplace integrals, transom-stern hollow spherical-Bessel/Taylor transfer functions, Havelock wave-resistance integration, and 2D free-surface ship-wake synthesis:

| Milestone | Physics / Kernel | External `Chine` Implementation | `Laminate` Entrypoint (`kochin.lam`) |
| :--- | :--- | :--- | :--- |
| **`k1_quad_gauss9`** | 3D non-planar quad $3\times 3$ Gauss–Legendre surface quadrature ($\partial_\xi\mathbf{x} \times \partial_\eta\mathbf{x}$ Jacobian + free-surface $z$-clamping) | `quadGauss3x3` (single-core Swift `Double`, heap-allocated `[[Vec3]]`/`[[Double]]`) | `@k1_quad_gauss9` (`103` AST lexemes; compiles to C99 SIMD & 256-thread Metal kernel) |
| **`k2_hollow_and_segment`** | Transom stern hollow transfer ($j_1(\beta)/\beta$ w/ 3-term Taylor) + 3D lifting-wake segment complex Fourier–Laplace integral $(e^{w_B}-e^{w_A})/(w_B-w_A)$ | `hollowTransfer` + `segmentPhaseTransform` (Swift `Double` + duplicated MSL in `hp_kochin_gl9`) | `@k2_hollow_and_segment` (`10` AST lexemes calling `hollow_transfer` & `seg_phase`) |
| **`k3_kochin_spectrum`** | Full 3D body-panel (2,304 GL nodes + evanescent $-45$ log-depth cutoff + transom hollow) **+ 3D lifting-wake** wave spectrum $(B^+(\sigma_m), B^-(\sigma_m))$ across $M$ modes | `kochinSpectrumCPU` (8-core GCD + `__sincos`) & `kochinSpectrumHybrid` (MLX Metal GPU for body panels + 8-core GCD CPU fallback for wakes) | `@k3_kochin_spectrum` (**`8` AST lexemes**; compiles to a **single fused 1,024-thread Metal GPU kernel** running both body panels and wakes) |
| **`k4_wave_resistance`** | Havelock free-surface wave-making resistance integral $R_W = \frac{\rho g^2}{\pi V^4 \sqrt{\nu}} \int \vert B\vert^2 \lambda\thinspace d\sigma$ (symmetric & asymmetric craft) | `computeKochinWaveResistance` | `@k4_wave_resistance` (`60` AST lexemes) |
| **`k5_kelvin_wake`** | 2D Kelvin ship-wake free-surface elevation $\zeta(x, y)$ with super-Gaussian high-$k$ filter $e^{-(\kappa/k_{\text{cap}})^4}$ & causal envelope | `computeFreeSurfaceElevation` (8-core GCD CPU loop) | `@k5_kelvin_wake` (`118` AST lexemes; compiles to zero-allocation 4,096-thread Metal GPU kernel) |

---

## 2. Code Size & Dictionary Factoring Comparison

| Codebase / Representation | Non-Comment SLOC | Syntactic Tokens / AST Lexemes | Ratio vs. `Laminate` | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **`Chine` Full 5-Function Swift + MLX/Metal** (`Kochin.swift` L100–218, 238–726 + `MetalPanelKernels.swift` L213–312, 805–934) | 769 | **6,332** | **6.15×–6.26×** | Duplicates body-panel physics across Swift (`Double`) and embedded MSL string (`Float`) |
| **`Chine` Core Math Loops + MLX/Metal Only** (excluding mesh patch helpers) | 657 | **5,573** | **5.42×–5.51×** | Pure numerical kernels + MLX host dispatch |
| **`Laminate` Inlined Base Primitives** | — | **5,058** AST lexemes | **5.00×** | All 46 dictionary words inlined down to Laminate's 35 base primitives |
| **`Laminate` Factored Source (`kochin.lam`)** | **51** (`54` total) | **`1,029` tokens** (`1,011` AST lexemes) | **1.00×** | `712` dictionary lexemes (`46` words: `18 [plumb]`, `28 [comp]`) + `299` entrypoint lexemes; longest line `702` chars; passes `./lam check -all -backend both` |

### Progressive Milestone Factoring Trajectory (`lam_kochin/history.json`)

| Step | Milestone Added | Factored AST Lexemes | Dictionary (`Words`) | Entrypoints | Inlined Primitives | Expansion Factor |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **K1** | `@k1_quad_gauss9` | **280** | 143 (`14w`) | 137 | 825 | **2.95×** (`33.9%`) |
| **K2** | `@k2_hollow_and_segment` | **484** | 197 (`21w`) | 287 | 1,275 | **2.63×** (`38.0%`) |
| **K3** | `@k3_kochin_spectrum` | **818** | 403 (`32w`) | 415 | 2,866 | **3.50×** (`28.5%`) |
| **K4** | `@k4_wave_resistance` | **886** | 677 (`41w`) | 209 | 4,555 | **5.14×** (`19.5%`) |
| **K5** | `@k5_kelvin_wake` | **1,011** | 712 (`46w`) | 299 | 5,058 | **5.00×** (`20.0%`) |

Notice Milestone K4 (`@k4_wave_resistance`): adding the entire Havelock wave-resistance solver grew the factored codebase by only **+68 net AST lexemes** (`818 -> 886`) while inlined primitive size jumped by **+1,689 lexemes** (`2,866 -> 4,555`), because `kochin_mode`, `seg_phase`, and `hollow_transfer` were factored across `@k2`, `@k3`, and `@k4`, shrinking `@k3_kochin_spectrum` itself to **8 AST lexemes** (`,,\ ~ [ kochin_mode . _ ] curry_map`).

---

## 3. Head-to-Head Performance Benchmark (Apple M1, 8-Core CPU + 8-Core GPU)

**Realistic Full-Craft Fixture (`lam_kochin/chine_fixture.json`)**:
- **256 curved 3D body panels** (160 starboard demihull panels w/ 10 stern transom panels + 96 submerged cambered main & aft lifting-hydrofoil panels = **2,304** Gauss–Legendre 3D quadrature nodes)
- **32 trailing-edge 3D lifting-wake segments** (main + aft hydrofoil horseshoe wake strips)
- **1,024 wave-number modes** ($\sigma_m \in [0.01, 18.01]$, $V = 7.5\text{ m/s}$, $\rho = 1025\text{ kg/m}^3$, $g = 9.80665\text{ m/s}^2$)
- **4,096 free-surface Kelvin wake field points** ($64 \times 64$ grid, $x \in [-4, 24]\text{ m}$, $y \in [0, 10]\text{ m}$ -> **4,194,304** mode-point wave evaluations)

### Wall-Clock & GPU Kernel Timings

| Workload | External `Chine` 8-Core GCD CPU (`swiftc -O`, `f64`) | External `Chine` MLX-Metal Hybrid (`GPU` + `GCD`, `f32`/`f64`) | `Laminate` 1-Core C99 (`clang -O3`, `f32`) | `Laminate` Metal GPU Sync Round-Trip (`commit`+`wait`) | `Laminate` Metal GPU Pipelined Kernel (`Apple M1`) | `Laminate` Metal Speedup vs. Best `Chine` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`k1`: 3D Quad $3\times 3$ GL Quadrature** (`256` panels $\to$ `2,304` nodes) | `0.0927 ms` *(1-core Swift)* | — *(runs on CPU in `Chine`)* | **`0.0079 ms`** (`32.2M` panels/s) | ~`0.16 ms` | **`0.0053 ms`** (`48.4M` panels/s) | **11.7×** (1-core C99) / **17.5×** (GPU kernel) |
| **`k3`: 3D Body + Wake Kochin Spectrum** (`256` panels + `32` wakes $\times$ `1,024` modes) | `9.653 ms` *(pure: `9.561 ms`)* | `3.640 ms` *(pure: `3.547 ms`)* | `33.876 ms` *(single core)* | **`1.345 ms`** | **`1.181 ms`** (`867k` modes/s) | **2.7×** (sync wall) / **3.1×** (GPU kernel vs. MLX) / **8.2×** (vs. `Chine` CPU) |
| **`k5`: 2D Kelvin Ship-Wake Field** (`1,024` modes $\times$ `4,096` points) | `15.309 ms` (`268k` pts/s) | — *(CPU-only in `Chine`)* | `69.405 ms` *(single core)* | **`0.900 ms`** | **`0.609 ms`** (`6.73M` pts/s, `6.89B` phasors/s) | **17.0×** (sync wall) / **25.2×** (GPU kernel) |
| **End-to-End (`k1` + `k3` + `k5`)** | `24.963 ms` | `18.949 ms` | `103.289 ms` *(1 core)* | **`2.253 ms`** | **`1.795 ms`** | **8.4×** (sync wall) / **10.6×** (GPU kernel) |

---

## 4. Numerical Parity Against 64-Bit Reference Oracles

| Quantity | 64-Bit Reference Oracle | External `Chine` (`cpuDouble` / `metalHybrid`) | `Laminate` (`C99 -O3` / `Apple M1 Metal GPU`) | `Laminate` Relative Error |
| :--- | ---: | ---: | ---: | ---: |
| **Havelock Wave Resistance $R_W$** | `40.192648 N` (`Chine` `f64`; standalone Python `f64` in `lam_ad` is `40.192671 N`) | `40.192648 N` / `40.192648 N` | `40.192662 N` (from Metal GPU spectrum) | **`3.49e-7`** (vs. `Chine` `f64`) |
| **`k1` 2,304 GL Nodes & Weights** | exact `f64` | `< 1e-15` | `max_abs = 3.25e-7`, `rms = 6.20e-8` | **`4.09e-8`** (rel to peak) |
| **`k3` 1,024-Mode Complex Spectrum** | exact `f64` | `3.62e-8` (MLX `f32`) | `max_abs = 6.07e-7`, `rms = 6.09e-8` (Metal) | **`1.18e-6`** (rel to peak) |
| **`k5` 4,096-Point Kelvin Wake $\zeta(x,y)$** | exact `f64` | `1.61e-19` (CPU `f64`) | `max_abs = 2.96e-8`, `rms = 4.89e-9` (Metal) | **`8.11e-7`** (rel to peak) |

---

## 5. Architectural Reasons Why `Laminate` Outperformed `Chine`

1. **Algorithmic Reformulation Discovered During Dictionary Factoring (`k1`, 11.7× CPU speedup)**:
   - To minimize static and dynamic cost in `@k1_quad_gauss9`, the 4-corner shape-function evaluation (`n0*p0 + n1*p1 + n2*p2 + n3*p3` plus separate `dXi` and `dEta` 4-corner blends at each of the 9 Gauss points) was replaced with a **2D Walsh–Hadamard bilinear basis transform** computed once per quad via `v3_sum_diff` and `pair_map`, reducing every Gauss point to four register `v3_fma2` operations with zero heap allocations (`7.9 µs` in single-core C99 vs. `92.7 µs` in `Chine` Swift Release).
2. **Whole-Kernel GPU Fusion vs. Hybrid Host/GPU Split (`k3`, 3.1× faster than `Chine` MLX-Metal)**:
   - In `Chine`, `kochinSpectrumHybrid` constructs 5 `MLXArray` objects per call, dispatches `hp_kochin_gl9` on Metal for body panels only, reads 4 `Float` arrays back to Swift, converts them to `Double`, and dispatches `DispatchQueue.concurrentPerform` on CPU for the 32 lifting-foil wake segments (`3.64 ms`).
   - In `Laminate`, `@k3_kochin_spectrum` (`8` AST lexemes) compiles *both* the 2,304 body-panel quadrature loops and the 32 removable-singularity wake-segment Fourier–Laplace integrals into a **single zero-allocation 282-line Metal compute kernel** (`generated_k3_kochin.metal`), executing in **`1.18 ms` GPU / `1.35 ms` synchronous wall time**.
3. **Target-Aware Pull-Array Register Streaming (`k5`, 25.2× GPU speedup)**:
   - `@k5_kelvin_wake` (`118` AST lexemes) zips `spectrum` and `sigma_weights` through `wave_disp` and `sym_fold` before mapping across `xy_points`. Laminate's compiler materializes that 1,024-mode table once in L1 cache on `TargetC` (hoisting `sqrt`/`exp` out of the 4,096-point loop), while keeping arrays `> 64` floats as **lazy pull-arrays** on `TargetMetal` (`generated_k5_kelvin.metal`, 103 lines, **0 bytes** of thread-local array memory — cutting GPU time from `3.42 ms` down to **`0.609 ms`**).
