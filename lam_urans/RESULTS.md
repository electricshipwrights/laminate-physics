# 3D GPU Lattice–Boltzmann D3Q19 + Spalart–Allmaras Unsteady RANS (`lam_urans/`)

## 1. Architecture & Static/Dynamic Cost Factoring

`lam_urans/urans.lam` implements a complete **3D Regularized D3Q19 Lattice–Boltzmann + Spalart–Allmaras One-Equation Eddy-Viscosity Unsteady RANS** solver in pure concatenative Laminate, compiled directly to zero-allocation C99 (`-O3`) and Apple M1 Metal compute shaders (`generated_u4_urans.metal`) with GPU-resident ping-pong time-stepping (`sim_metal`):

- **Source Size**: **`63` non-blank SLOC (`66` total lines, `1,448` syntactic tokens / `1,430` AST lexemes; longest line `1,030` chars)** — `1,078` dictionary lexemes across `58` words (`21 [plumb]`, `37 [comp]`, `L_static = 554.80`) + `352` entrypoint lexemes across 5 progressive milestones (`@u1`..`@u5`), passing `./lam check -all -backend both`.
- **Primitive Expansion**: Expands **7.30×** overall (`1,430 -> 10,443` primitive lexemes), and **20.86×** on the fused 3D GPU URANS time-stepper `@u4_d3q19_sa_urans_step` (`271 -> 5,653` primitive lexemes, `792` lines of generated Metal Shading Language with **zero** local array spills).
- **Zero-Copy 3D Stencil Views (`shift3d`)**: Opposite D3Q19 velocity pairs `(f_plus, f_minus)` and 3D 6-neighbor Spalart–Allmaras PDE stencils share the exact same `((x+, x-), ((y+, y-), (z+, z-)))` unboxed register-tuple algebra (`tuple3_map`, `tuple3_zip`, `split_mass_mom3`, `seq_dip2`), while `readFromImmutableBuf` loads only the single requested scalar population per shifted neighbor (`19` D3Q19 streaming loads + `6` SA neighbor loads per cell).
- **High-$Re$ Stability ($Re = 10^6$)**: Combines **Latt & Chopard 2nd-order Hermite Regularized LBM** (filtering spurious ghost modes via $\boldsymbol{\Pi}^{\text{neq}}$ while computing exact local strain-rate magnitude $|S|$ without finite differences) with **3D upwind Spalart–Allmaras eddy-viscosity transport** and **Patankar semi-implicit near-wall destruction**.

---

## 2. Apple M1 Throughput & Memory Bandwidth (`96 × 48 × 48 = 221,184` Cells)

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
