# Reverse-Mode Differentiable Laminate (`./lam grad`) vs. External `Chine` Forward-Mode `Dual3` AD

## 1. Overview & Concatenative Adjoint Duality

`./lam grad` (`pkg/lam/grad.go`) implements a deterministic **source-to-source Reverse-Mode Automatic Differentiation** compiler pass over Laminate's differentiable subset, differentiating `.lam` programs *into pure `.lam` programs* with **zero hand-written derivative code**:

1. **Higher-Order Quotation Defunctionalization (`DefunctionalizeSeq`)**: Eliminates stack-resident quotations (`'`, `\`, `i`, and higher-order tuple helpers) into a flat first-order `.lam` AST where quotations appear only as static block arguments to `map`, `zip`, additive `reduce`, and `branch`. *(Every primitive is differentiable, including `slice`, `at`, `branch`, `scan` and every `reduce`; see the table in the README.)*
2. **Concatenative Reverse-Mode AD (`DifferentiateSeq`)**: Exploits linear stack dualities with zero dynamic tape overhead:
   - `(f g)† = g† f†`
   - `^† = +`, `+† = ^`, `_† = zero`, `~† = ~`
   - `,† = .`, `.† = ,`, `([Q] \)† = [Q†] \`, `shift3d(d)† = shift3d(-d)`
   - Nonlinear scalar & SOAC operations (`*`, `/`, `sin`, `cos`, `exp`, `sqrt`, `select`, `map`, `zip`, additive `reduce`) pack a minimal unboxed right-nested `pair` tape in registers (`SymVal` SROA).
3. **Dictionary Factoring Rediscovers AD Algebra**: Expanding the combined primal + reverse-mode VJP corpus (`lam_ad/kochin_ad.lam`) produces `16,502` primitive lexemes (`12,447` pre-factoring lexemes). Dictionary factoring compresses the combined forward + adjoint 3D mesh-to-Kochin wave-resistance engine **5.55×** down to **`2,986` syntactic tokens (`2,972` AST lexemes across `155` non-blank lines / `158` total lines, `152` words, longest line `5,288` chars)** — factoring out `mul_fwd_tape` / `mul_bwd_pair` (the product rule), `select_fwd_tape` / `select_f32_bwd` (branch-mask routing), `map_unzip_tape` / `zip_unzip_bwd` (reverse SOAC unzipping), `safe_sqrt_bwd`, and the self-adjoint 2D Walsh–Hadamard bilinear butterfly.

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

## 3. Apple M1 Speed & Algorithmic Comparison: `Laminate` Reverse-Mode vs. External `Chine` `Dual3` Forward-Mode

*(Note on algorithmic vs. hardware speedup: `Chine` is an external Swift codebase using 3-lane forward-mode dual numbers `Dual3`, which require $\lceil N_{\text{DOF}} / 3 \rceil = 1{,}024$ forward sweeps for `3,072` vertex coordinates, whereas reverse-mode AD computes all `3,072` sensitivities in a **single** backward pass. Thus, even on 1 CPU core in C99 (`105.29 ms`), reverse-mode AD is `73.3×–145.1×` faster than 8-core forward-mode `Dual3`, and running that reverse pass on the M1 Metal GPU (`10.104 ms`) adds a **`10.4×` hardware speedup** for a combined `763×–1,512×` end-to-end gain.)*

| Benchmark / Metric (`256` panels, `32` wakes, `~1,024` wave modes) | External `Chine` `KochinAD.swift` (`Dual3`) | `Laminate` `kochin_ad.lam` (Reverse AD) | Speedup / Ratio |
| :--- | ---: | ---: | ---: |
| **Hand-Written AD Source Lines** | `2,144` SLOC (`KochinAD` + `ADPrimitives`) | **`0` SLOC** (`./lam grad` auto-VJP) | **Zero manual AD** |
| **Total Primal + AD Source Size** | `2,913` SLOC (`~24,000` tokens) | **`155` SLOC (`2,986` tokens / `2,972` lexemes)** | **~8.0× fewer tokens** |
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
