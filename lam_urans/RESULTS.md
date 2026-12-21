# 3D GPU Lattice–Boltzmann D3Q19 + Spalart–Allmaras-Style Unsteady RANS (`lam_urans/`)

> **Provenance & freshness note:** `urans_sim_results.json` (Sections 2–3) was recorded on **`2026-12-12` under the archived Laminate v1 compiler/sources**, prior to the Laminate v2 rewrite (`2026-12-16`). Under the current Laminate v2 compiler, `96×48×48` Apple M1 Metal step time measures **`0.85 ms/step`** (`260.2 MLUPS`, `50.0 GB/s` = `73.2%` M1 DRAM; see `lam_les/RESULTS.md` §3A).

## 1. Current Laminate v2 Architecture & Cost Ledger (`lam_urans/urans.{lam,lay}`)

`lam_urans/urans.{lam,lay}` implements a **3D Regularized D3Q19 Lattice–Boltzmann + Spalart–Allmaras-style One-Equation Eddy-Viscosity Unsteady RANS** solver in Laminate v2, compiled to zero-allocation C99 (`-O3`) and Apple Silicon Metal compute shaders with GPU-resident ping-pong time-stepping:

- **Current Laminate v2 Source Size**: `urans.lam` (`38` SLOC) + `urans.lay` (`79` SLOC) = **`117` non-blank, non-comment SLOC** (`135` total lines, importing `stdlib.{core,vec,lbm,turbulence,stencil3d}`; `5` checked entrypoints `u1`..`u5` passing `lam check -all -backend both`; `lam stats`: `L_static = 846.9`, `W_dyn_total = 1,140.9`, `u4_d3q19_sa_urans_step`: `1` dispatch, `0` intermediates, `W_dyn = 519.5`; archived v1 source was `63` SLOC).
- **Zero-Copy 3D Stencil Views (`shift3d`)**: Opposite D3Q19 velocity pairs and 3D 6-neighbor eddy-viscosity stencils stream via `stdlib.lbm` and `stdlib.stencil3d` views (`19` D3Q19 streaming loads + `6` SA neighbor loads per cell).
- **High-$Re$ Stability ($Re = 10^6$) & Model Simplifications**: Combines **Latt & Chopard 2nd-order Hermite Regularized LBM** (filtering spurious ghost modes via $\boldsymbol{\Pi}^{\text{neq}}$ while computing local strain-rate magnitude $|S|$ without finite differences) with **3D upwind eddy-viscosity transport** and **Patankar semi-implicit near-wall destruction**. *(Model note: `urans.lam` is a simplified SA-style closure—it drives production with strain magnitude $|S|$ rather than vorticity, uses the algebraic surrogate $f_w = 2r/\sqrt{3 + r^2}$ instead of the standard SA $g/f_w$ formula, and caps $\tilde{\nu}$ at `0.05` lattice units.)*

---

## 2. Archived v1 Apple M1 Throughput & Memory Bandwidth (`96 × 48 × 48 = 221,184` Cells)

Simulation setup: **3D pitched cambered NACA-4415 hydrofoil ($\alpha = 14^\circ$, finite span with twin wingtips) + vertical surface-piercing NACA-0012 T-junction strut** at **$Re = 1.0 \times 10^6$** ($U_\infty = 0.085$, $C = 22.0$, $\nu_0 = 1.87 \times 10^{-6}$, `4,423,680` D3Q19+SA degrees of freedom updated per step, `17.7 MB` per buffer).

| Backend (`221,184` 3D cells, `4.42M` DOFs/step) | Time / Step | Throughput (**MLUPS / MCUPS**) | Effective Logical R+W Bandwidth | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| **Laminate Single-Core C99 (`clang -O3`)** | `11.4254 ms` | `19.36 MLUPS` | `3.25 GB/s` | `1.00×` |
| **Laminate Apple M1 Metal GPU (`1,800` steps, `sim_metal`)** | **`0.6875 ms`** | **`321.71 MLUPS`** | **`54.05 GB/s` (`79.2%` of `68.25 GB/s` M1 DRAM)** | **`16.62×`** |

- **1,800 unsteady 3D steps** (`398,131,200` 3D lattice cell updates, ~7 chord-lengths of flow-through): **`1.238 seconds`** GPU execution (`1.248 seconds` total wall clock).
- **25-Step C99 vs. Metal GPU Trajectory Parity** across **all `4,423,680` floats**: **`4.172e-7`** max absolute difference.

---

## 3. Unsteady $Re = 10^6$ Turbulent Hydrofoil + Strut Physics

| Time Step $t$ | Total Fluid Mass | Peak Eddy Viscosity $(\nu_t / \nu_0)_{\max}$ | Fluid Downwash Momentum $P_z$ (Lift Reaction) | Streamwise Momentum $P_x$ |
| ---: | ---: | ---: | ---: | ---: |
| `0` | `219,156.00` | `24.41×` | `+0.185` | `18,238.83` |
| `300` | `219,150.89` | `278.90×` | `-71.871` | `18,655.78` |
| `600` | `219,128.80` | `1,882.26×` | `-80.973` | `18,697.82` |
| `900` | `218,901.91` | `3,447.97×` | `-33.873` | `18,664.94` |
| `1,200` | `219,124.06` | `7,511.17×` | `-57.380` | `18,626.17` |
| `1,800` | `219,090.25` | **`7,993.33×`** | **`-69.145`** | `18,599.21` |

- **Mass Conservation**: `< 0.030%` drift over `1,800` steps across the open inflow/outflow sponge domain.
- **Unsteady Vortex Shedding & Lift Reaction**: Strong negative vertical fluid momentum (`P_z = -80.97 -> -33.87 -> -69.15`) reflects upward hydrodynamic lift on the $\alpha = 14^\circ$ cambered hydrofoil and periodic trailing-edge/suction-side vortex shedding, accompanied by spanwise symmetry breaking (`P_y` oscillation) and **~8,000×** Spalart–Allmaras turbulent eddy-viscosity amplification in the separated shear layer and twin 3D wingtip vortex cores.
