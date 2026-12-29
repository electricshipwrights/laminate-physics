# Reverse-Mode Differentiable Laminate (`@grad`) — 3D Mesh Wave-Drag Adjoints & Shape Optimization (`lam_ad/`)

> **Provenance & freshness note:** The optimization results in `opt_results.json` and the timings reported below come from **`2026-12-12` under the archived Laminate v1 compiler/sources**, prior to the Laminate v2 rewrite (`2026-12-16`). Note that `bench_ad*.json` are input fixtures holding no timing records, so the **Laminate-side timing figures (`10.10 ms` / `105.3 ms`) have no checked-in JSON record**, in addition to **`Chine` being an external unbundled Swift codebase with no reproduction script in this repository**.

## 1. Current Laminate v2 Reverse-Mode AD Architecture (`lam_ad/kochin_ad.{lam,lay}`)

- **Source Size**: `kochin_ad.lam` (`17` SLOC) + `kochin_ad.lay` (`147` SLOC) = **`164` non-blank, non-comment SLOC** (`198` total lines, importing `stdlib.{core,vec,waves,panels}` and `lam_kochin`).
- **Entrypoints (`6` checked in `lam_ad/problems.json`)**: `ad0_prep_panels`, `ad1_mode_adjoints`, `ad2_mesh_vertex_grad`, plus in-memory `@grad` entrypoints `kochinMeshRw`, `kochinCoeffsRw`, and `kochinCoeffsRwF32` (passing `lam check -all -backend all` and `-grad`).
- **Zero Hand-Written Adjoints**: Laminate v2 synthesizes reverse-mode VJP stages directly from `@grad`-annotated `.lay` kernels (`lam check -grad`), using zero-atomic 2D GPU transposed reductions to accumulate wave-drag gradients back to all `3,072` 3D curved-quad mesh vertex coordinates. *(The archived `2026-12-12` v1 corpus used source-to-source differentiation across `155` v1 SLOC.)*

---

## 2. Numerical Parity (`3,072` 3D Curved-Panel Vertex Partial Derivatives)

Craft configuration: **`256` curved 3D panels** (`160` starboard hull & transom panels + `96` cambered main/aft submerged hydrofoil panels = **`3,072` 3D vertex coordinates**, `2,304` 3×3 Gauss–Legendre quadrature points) + **`32` trailing-edge lifting-wake segments** $\times$ **`1,024` wave modes** at $V = 7.5\text{ m/s}$ ($Fn \approx 0.85$).

- **Primal wave resistance reconciliation**:
  - Standalone 64-bit Python reference (`scripts/gen_lam_ad.py`): `40.192671 N`
  - External `Chine` `Dual3` / `Kochin.swift` (64-bit, slight panel-setup difference; `Chine` is an external Swift reference codebase not bundled in this repo): `40.192648 N` (compared against `kochin.lam`'s `40.192662 N`, `3.49e-7` rel. diff)
  - `Laminate` `kochin_ad.lam` (`@ad1_mode_adjoints`) Apple M1 Metal GPU (32-bit): `40.192645 N` (**`6.38e-7`** relative difference vs. standalone Python `f64` `40.192671 N`)
- **Full-vector C99 vs. Metal GPU parity**: Across **all `3,072`** 3D vertex partials, maximum C99 `-O3` vs. Apple M1 Metal GPU difference is **`9.537e-7 N/m`**.
- **64-bit central finite-difference spot-check (`9` stratified DOFs)**: Evaluated across **9 sampled vertex coordinates** spanning transom stern, aft/midship/bow hull, and main/aft hydrofoils (`scripts/gen_lam_ad.py`), maximum `|Laminate - FD64|` error is **`2.55e-7 N/m`**:

| Sampled 3D Mesh DOF `(panel, corner, axis)` | Component | 64-bit Central FD | External `Chine` `Dual3` (f64) | `Laminate` Metal GPU (f32) | `|Laminate - FD64|` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `(  0, 0, x)` | Transom stern + hollow transfer | `-0.0563780` | `-0.0563780` | `-0.0563780` | `1.71e-8` |
| `(  0, 1, y)` | Transom stern beam | `-0.2351044` | `-0.2351043` | `-0.2351044` | `9.03e-9` |
| `(  0, 2, z)` | Transom stern draft | `+3.4749436` | `+3.4749428` | `+3.4749436` | `1.90e-9` |
| `( 35, 1, y)` | Aft-quarter curved hull | `-0.7794628` | `-0.7794626` | `-0.7794626` | `1.56e-7` |
| `( 85, 2, y)` | Midship waterline hull | `+0.0102292` | `+0.0102291` | `+0.0102291` | `1.12e-7` |
| `(142, 3, z)` | Forward bow entry hull | `+0.1504941` | `+0.1504940` | `+0.1504943` | `2.55e-7` |
| `(165, 0, z)` | Main hydrofoil camber/depth | `+0.1855637` | `+0.1855636` | `+0.1855638` | `1.09e-7` |
| `(190, 2, x)` | Main hydrofoil chord | `-0.2839806` | `-0.2839806` | `-0.2839808` | `1.97e-7` |
| `(235, 1, z)` | Aft hydrofoil camber/depth | `-0.4004798` | `-0.4004797` | `-0.4004796` | `2.54e-7` |

---

## 3. Archived v1 Apple M1 Speed & Algorithmic Comparison (`2026-12-12`)

*(Note on algorithmic vs. hardware speedup and provenance: `Chine` is an external unbundled Swift codebase—no script in this repository reproduces its timings—using 3-lane forward-mode dual numbers `Dual3`, which require $\lceil N_{\text{DOF}} / 3 \rceil = 1{,}024$ forward sweeps for `3,072` vertex coordinates, whereas reverse-mode AD computes all `3,072` sensitivities in a **single** backward pass. In the archived `2026-12-12` v1 run, Laminate took `105.29 ms` on 1 CPU core in C99 and `10.104 ms` on the M1 Metal GPU, a **`10.4×` GPU hardware speedup**.)*

| Benchmark / Metric (`256` panels, `32` wakes, `~1,024` wave modes, archived v1) | External `Chine` `KochinAD.swift` (`Dual3`, unbundled) | `Laminate` `kochin_ad` (Reverse AD) | Speedup / Ratio |
| :--- | ---: | ---: | ---: |
| **Hand-Written AD Source Lines** | `2,144` SLOC (`KochinAD` + `ADPrimitives`) | **`0` SLOC** (`@grad` auto-VJP) | **Zero manual AD** |
| **Total Primal + AD Source Size** | `2,913` SLOC | **`164` v2 SLOC** (`155` archived v1 SLOC) | — |
| **3 Global Shape DOFs** (`1` `Dual3` pass, 8-core GCD) | `14.919 ms` (`1-core`: `62.70 ms`) | **`10.104 ms`** (returns all `3,072` DOFs!) | **1.48× faster** |
| **66 Global Hull+Foil Shape DOFs** (`22` `Dual3` passes, 8c) | `328.227 ms` (`1-core`: `1,379.4 ms`) | **`10.104 ms`** (Apple M1 Metal GPU) | **32.5× faster** |
| **All 3,072 3D Vertex Partials** (8-core sparse `panelIsMoving`) | `7,712.9 ms` (`1,024` `Dual3` passes) | **`10.104 ms` GPU** (`1-core C99`: `105.29 ms`, `10.4×`) | **763× combined** (`73.3×` 1c C99) |
| **All 3,072 3D Vertex Partials** (8-core dense tangent basis) | `15,277.5 ms` (`1,024` `Dual3` passes) | **`10.104 ms` GPU** (`0.008 + 1.043 + 9.054 ms`) | **1,512× combined** (`145.1×` 1c C99) |

---

## 4. 3D Constant-Displacement Hull + Hydrofoil Wave-Cancellation Shape Optimization

Using `scripts/optimize_hull_ad.py` driving Laminate's compiled adjoint kernels across `40` smooth 3D hull beam/waterline, submerged bow-bulb, keel-rocker, and main/aft hydrofoil reflex-camber modes (`3,072` 3D vertex partials chained through exact closed-form displaced-volume preservation $\nabla(\boldsymbol{\theta}) \equiv \nabla_0 = 1.777506\text{ m}^3$ per demihull, $|\Delta\nabla| < 10^{-15}\text{ m}^3$):

- **Baseline Havelock Wave Resistance ($R_W$)**: `40.1927 N`
- **Optimized Wave-Cancelled Craft ($R_W$)**: **`28.7977 N` (`-28.35%` wave drag reduction)**
- **Displaced Hull Volume**: `1.777506 m³ -> 1.777506 m³` (**exact constant displacement**)
- **Wall-Clock Optimization Time**: `4.72 s` (`10` L-BFGS iterations)
