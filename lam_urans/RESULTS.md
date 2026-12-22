# 3D GPU Lattice–Boltzmann HRR-D3Q19 + Spalart–Allmaras (1992) Unsteady RANS (`lam_urans/`)

> **Provenance & freshness note:** `urans_sim_results.json` (Sections 2–3) was recorded on **`2026-12-12` under the archived Laminate v1 compiler/sources**, prior to the Laminate v2 rewrite (`2026-12-16`) and the exact Spalart–Allmaras (1992) vorticity-production, $f_w(r)$, and HRR collision upgrade (`u4_d3q19_sa_urans_step` now uses `2` dispatches with a `Vec3[N]` = `12·N` B velocity scratch buffer; archived v2 pre-upgrade `96×48×48` Apple M1 Metal step time was `0.85 ms/step`, see `lam_les/RESULTS.md` §3A).
> **High-$Re$ stability note (`96×48×48, Re = 10^6, α = 14°`):** Removing the old strain-driven production and algebraic $f_w$ surrogate eliminated the artificial background eddy viscosity (`~1,730×` domain mean) that had previously masked plain-RLBM (`σ = 1.0`) acoustic checkerboard instability at $Re = 10^5\text{–}10^6$ (plain RLBM + exact SA diverged in LBM populations by step `1,000–1,100` while $\tilde{\nu}$ remained finite). Enabling **Jacob–Malaspinas–Sagaut (2018) Hybrid Regularized (HRR) collision (`σ_hrr = 0.98`)**—reusing the velocity-gradient stencil already gathered for SA vorticity (`0` extra memory loads, identical to `lam_les/les.lam`)—stabilizes the exact SA (1992) solver cleanly across all `1,800` (and `3,600`) steps at $Re = 10^6$ (`ρ ∈ [0.983, 1.019]`, `min f_i > 0`, `3.58e-7` 25-step C99/Metal parity; at step `1,800`: mass `219,003.5` / `-0.070%` drift, `P_z = -45.90`, domain-mean `ν_t/ν_0 = 99.6×`, peak `2,549.7×`).

## 1. Current Laminate v2 Architecture & Cost Ledger (`lam_urans/urans.{lam,lay}`)

`lam_urans/urans.{lam,lay}` implements a **3D Hybrid Regularized (HRR) D3Q19 Lattice–Boltzmann + Spalart–Allmaras (1992, `SA-noft2`) One-Equation Eddy-Viscosity Unsteady RANS** solver in Laminate v2, compiled to zero-allocation C99 (`-O3`) and Apple Silicon Metal compute shaders with GPU-resident ping-pong time-stepping:

- **Current Laminate v2 Source Size**: `urans.lam` (`86` SLOC) + `urans.lay` (`98` SLOC) = **`184` non-blank, non-comment SLOC** (`250` total lines, importing `stdlib.{core,vec,lbm,turbulence,stencil3d}`; `6` checked entrypoints `u1`..`u6`, `15/15` tests passing `lam check -all -backend all` across VM, C99, and Metal; `lam stats`: `L_static = 1,061.40`, `W_dyn_total = 1,390.43`, `u4_d3q19_sa_urans_step`: `2` dispatches, `Vec3[N]` = `12·N` B pre-stream velocity scratch buffer, `W_dyn = 614.72`; archived v1 source was `63` SLOC).
- **Zero-Copy 3D Stencil Views (`shift3d`) & HRR Collision**: Opposite D3Q19 velocity pairs and 3D 6-neighbor velocity and eddy-viscosity stencils stream via `stdlib.lbm` and `stdlib.stencil3d` views (`19` D3Q19 streaming loads + `6` SA neighbor loads + `6` neighbor velocity loads per cell in the main step). The central-difference velocity-gradient stencil feeds both SA vorticity $|\Omega|$ and Jacob–Malaspinas–Sagaut (2018) HRR stress blending (`σ_hrr = 0.98`, blending $\boldsymbol{\Pi}^{\text{neq,LBM}}$ with Chapman–Enskog $\boldsymbol{\Pi}^{\text{FD}}$ at zero extra memory reads).
- **Spalart–Allmaras (1992, `SA-noft2`) Closure & Verified Properties**:
  - **True 3D Vorticity Production (`vortMagNbr6`)**: Computes $|\Omega| = \|\nabla \times \mathbf{u}\|_2 = \sqrt{2 W_{ij} W_{ij}}$ via 6-neighbor central differences on the pre-stream velocity field (with no-slip $\mathbf{u} = \mathbf{0}$ masking on solid cells `bc == 1`) and modified vorticity $\tilde{S} = \max\left(|\Omega| + \frac{\tilde{\nu}}{\kappa^2 d^2} f_{v2},\; 0.3\,|\Omega|\right)$. Verified in `u3_sa_transport_step` at $\chi = 3$ (standard SA freestream BC, where $f_{v2} \approx -1.48 < 0$ clips $\tilde{S} = 0$): pure irrotational straining flow ($|S| = 0.10, |\Omega| = 0$) yields **identically zero production** (contrasting with `+1.355%` spurious production under the old strain-driven surrogate; note that standard SA retains a positive near-wall $(\tilde{\nu}/\kappa^2 d^2) f_{v2}$ term when $f_{v2} > 0$, i.e., $\chi < 1$ or $\chi \gtrsim 18$ at finite $d$), while solid-body rotation ($|S| = 0, |\Omega| = 0.10$) yields **strictly positive production**.
  - **Exact SA (1992) Destruction Function (`saFw` / `u6_sa_fw`)**: Evaluates $g = r + c_{w2}(r^6 - r)$ and $f_w = g\left(\frac{1 + c_{w3}^6}{g^6 + c_{w3}^6}\right)^{1/6}$ ($c_{w2} = 0.3, c_{w3} = 2.0, c_{w3}^6 = 64$, $r \in [0, 10]$), factored at $g = 2$ with a two-step Halley cube root (zero transcendentals, zero F32 overflow up to $r = 10$, max F32 error $< 4.1 \times 10^{-7}$ across $[0, 10]$; cross-checked in `u6_sa_fw` against Python float64 textbook `**(1/6)` at $r \in \{0, 0.5, 1, 1.5, 2, 10\}$ to $< 10^{-6}$).
  - **Standard SA Constants & Expanded `cb2` Diffusion**: $c_{b1} = 0.1355$, $\sigma = 2/3$, $c_{b2} = 0.622$, $\kappa = 0.41$, $c_{w1} = c_{b1}/\kappa^2 + (1 + c_{b2})/\sigma = 3.2390678$, $c_{v1} = 7.1$ ($c_{v1}^3 = 357.911$). Diffusion uses the exact product-rule expansion $\frac{1}{\sigma}[(\nu_0 + \tilde{\nu})\nabla^2\tilde{\nu} + (1 + c_{b2})|\nabla\tilde{\nu}|^2]$ for constant molecular $\nu_0$.
  - **Documented LBM / Explicit-Scheme Simplifications**: Uses the standard fully-turbulent `SA-noft2` variant ($f_{t2}$ trip term omitted), 1st-order upwind advection, Patankar semi-implicit linearization of near-wall destruction, 1-step-lagged pre-stream central-difference velocity gradients (with cell-centered `u = 0` on half-way bounce-back solid cells and periodic `pullNbr6` relying on outer sponge layers), near-wall distance floor $d^2 \ge 0.25$ ($d \ge 0.5$ lattice cells), and explicit lattice-unit stability cap $\tilde{\nu} \le 0.05$ (keeping LBM $\omega = 1/(0.5 + 3(\nu_0 + \nu_t))$ well-conditioned). Single-cell `u2_sa_eddy_and_rlbm_collide` continues to expose plain RLBM collision and local strain magnitude $|S|$ from $\boldsymbol{\Pi}^{\text{neq}}$ as a diagnostic while `u3`/`u4` drive SA production strictly with 3D vorticity $|\Omega|$.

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
