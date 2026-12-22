# Head-to-Head Benchmark: External `Chine` (Swift / GCD / MLX-Metal) vs. `Laminate` (Archived v1 Benchmark)

> **Provenance & freshness note:** All timings and code-size metrics below come from **`2026-12-12` under the archived Laminate v1 compiler/sources**, prior to the Laminate v2 rewrite (`2026-12-16`). Current Laminate v2 source splits the corpus across `kochin_core.{lam,lay}` and `kochin.{lam,lay}` (`275` non-blank, non-comment SLOC total; `kochin.lam` is now a 4-line delegating file; `5` checked entrypoints passing `lam check -all -backend both`). Note that `bench_k3_1024.json` and `bench_k5_4096.json` are input fixtures containing no timing records, so the **Laminate-side timing figures (`1.80 ms`, etc.) have no checked-in JSON record**, in addition to **`Chine` being an external unbundled Swift/MLX codebase with no reproduction script in this repository**.

## 1. Selected Subsystem: 3D Kochin Free-Surface Wave-Resistance & 2D Kelvin Ship-Wake Engine

*(Note: `lam_kochin/chine_fixture.json` captures the shared 3D craft mesh and Python reference samples; `ref_zeta_sample` was regenerated with the post-P0-5 corrected Kelvin wake formula and no longer reflects the pre-fix archived `Chine` output.)*

From `Chine` (`Sources/ChineKernels/Kochin.swift` + `Sources/ChineKernels/MetalPanelKernels.swift`), we selected the **3D Kochin Free-Surface Wave-Resistance & 2D Kelvin Ship-Wake Subsystem** — a potential-flow hydrodynamics pipeline combining 3D curved surface differential geometry, removable-singularity complex Fourier–Laplace integrals, transom-stern hollow spherical-Bessel/Taylor transfer functions, Havelock wave-resistance integration, and 2D free-surface ship-wake synthesis:

| Milestone | Physics / Kernel | External `Chine` Implementation | `Laminate` Entrypoint (`kochin.lay`) |
| :--- | :--- | :--- | :--- |
| **`k1_quad_gauss9`** | 3D non-planar quad $3\times 3$ Gauss–Legendre surface quadrature ($\partial_\xi\mathbf{x} \times \partial_\eta\mathbf{x}$ Jacobian + free-surface $z$-clamping) | `quadGauss3x3` (single-core Swift `Double`, heap-allocated `[[Vec3]]`/`[[Double]]`) | `k1_quad_gauss9` (compiles to C99 SIMD & 256-thread Metal kernel) |
| **`k2_hollow_and_segment`** | Transom stern hollow transfer ($j_1(\beta)/\beta$ w/ 3-term Taylor) + 3D lifting-wake segment complex Fourier–Laplace integral $(e^{w_B}-e^{w_A})/(w_B-w_A)$ | `hollowTransfer` + `segmentPhaseTransform` (Swift `Double` + duplicated MSL in `hp_kochin_gl9`) | `k2_hollow_and_segment` (calling `hollowTransfer` & `segPhasePair` from `stdlib.waves`) |
| **`k3_kochin_spectrum`** | Full 3D body-panel (2,304 GL nodes + evanescent $-45$ log-depth cutoff + transom hollow) **+ 3D lifting-wake** wave spectrum $(B^+(\sigma_m), B^-(\sigma_m))$ across $M$ modes | `kochinSpectrumCPU` (8-core GCD + `__sincos`) & `kochinSpectrumHybrid` (MLX Metal GPU for body panels + 8-core GCD CPU fallback for wakes) | `k3_kochin_spectrum` (runs both body panels and wakes on GPU) |
| **`k4_wave_resistance`** | Havelock free-surface wave-making resistance integral $R_W = \frac{\rho g^2}{\pi V^4 \sqrt{\nu}} \int \vert B\vert^2 \lambda\thinspace d\sigma$ (symmetric & asymmetric craft) | `computeKochinWaveResistance` | `k4_wave_resistance` |
| **`k5_kelvin_wake`** | 2D Kelvin ship-wake free-surface elevation $\zeta(x, y)$ with super-Gaussian high-$k$ filter $e^{-(\kappa/k_{\text{cap}})^4}$ & causal envelope | `computeFreeSurfaceElevation` (8-core GCD CPU loop) | `k5_kelvin_wake` (4,096-thread Metal GPU kernel) |

---

## 2. Source Size & Archived v1 Code-Size Comparison

- **Current Laminate v2 source (`2026-12-16`+):** `kochin_core.lam` (`76` SLOC) + `kochin_core.lay` (`127` SLOC) + `kochin.lam` (`2` SLOC / 4 lines delegating) + `kochin.lay` (`70` SLOC) = **`275` non-blank, non-comment SLOC** (`309` total lines, importing `stdlib.{core,vec,waves,panels}`; `lam stats`: `L_static = 694.8`, `W_dyn_total = 46,484.8`).
- **Archived Laminate v1 comparison (`2026-12-12`):**

| Codebase / Representation *(archived v1 comparison)* | Non-Comment SLOC | Syntactic Tokens | Notes |
| :--- | ---: | ---: | :--- |
| **`Chine` Full 5-Function Swift + MLX/Metal** (`Kochin.swift` + `MetalPanelKernels.swift`) | 769 | 6,332 | External Swift + embedded MSL |
| **`Chine` Core Math Loops + MLX/Metal Only** | 657 | 5,573 | Pure numerical kernels + MLX host dispatch |
| **Archived `Laminate` v1 (`kochin.lam`, pre-v2)** | 51 | 1,029 | Superseded by typed v2 `kochin_core.{lam,lay}` + `kochin.{lam,lay}` (`275` SLOC) |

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
| **`k5` 4,096-Point Kelvin Wake $\zeta(x,y)$** | exact `f64` *(archived pre-P0-5)* | `1.61e-19` (CPU `f64`, *pre-P0-5*) | `max_abs = 2.96e-8`, `rms = 4.89e-9` (Metal, *pre-P0-5*) | **`8.11e-7`** *(archived pre-P0-5; see note below)* |

> **P0-5 Kelvin wake correction note:** The archived `k5` parity row (`1.61e-19` vs. external `Chine`'s `computeFreeSurfaceElevation`) predates the P0-5 fix in `lam_kochin/kochin.lay` and `kochin_core.lam`. The original port faithfully reproduced two errors from upstream `Chine`: a `0.5×` amplitude factor (`0.25×` wave energy flux relative to `k4_wave_resistance`) and a `90°` phase shift (`Im[B e^{ip}]` instead of `Re[B e^{ip}]`). `k5_kelvin_wake` now implements the physically verified Wehausen & Laitone (1960) eq. 13.36 formula (validated against `k4` transverse wave-cut energy flux to `1e-9` and the 2D Fourier Kelvin Green's function in `scripts/validate_kelvin_wake.py`), and therefore intentionally diverges from the archived `Chine` output until upstream `Chine` applies the same fix.

---

## 5. Architectural Notes (Archived v1 Benchmark Context)

1. **Bilinear Basis Transform (`k1`):** Replacing separate 4-corner shape-function evaluations at each of the 9 Gauss points with a 2D bilinear basis transform computed once per quad reduced per-point operations with zero heap allocations (`7.9 µs` in single-core C99 in the archived v1 run).
2. **Whole-Kernel GPU Fusion (`k3`):** Both the 2,304 body-panel quadrature loops and the 32 wake-segment Fourier–Laplace integrals execute on GPU without round-tripping intermediate arrays back to the host.
3. **Target-Aware Pull-Array Register Streaming (`k5`):** Keeping the 1,024-mode dispersion table as a lazy pull-array on Metal avoids thread-local scratch spills (`0.609 ms` GPU kernel time in the archived v1 run).
