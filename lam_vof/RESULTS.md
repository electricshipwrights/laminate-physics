# High-Resolution 3D VOF Grid-Convergence & 6-Configuration Ablation (`lam_vof/vof3d.{lam,lay}`)

> **Provenance & freshness note:** The convergence table below (`convergence_results.json`) was recorded on **`2026-12-12` under the archived Laminate v1 compiler/sources**, prior to the Laminate v2 rewrite (`2026-12-16`) and subsequent updates (`2026-12-21`).

## 1. Laminate Corpus & Benchmark Configuration — 3D LeVeque (1996) Swirling Sphere
- **Current Laminate v2 Source**: `lam_vof/vof3d.lam` (`44` SLOC) + `lam_vof/vof3d.lay` (`141` SLOC) = **`185` non-blank, non-comment SLOC** (`222` total lines, importing `stdlib.{core,vec,vof,stencil3d,sdf_brick}`; `3` checked entrypoints: `vof1_mules_limiters`, `vof2_mules_advance`, and `@grad vof3_evolve_two_level_f64`; passes `lam check -all -backend both`; archived v1 source was `36` SLOC)
- **Unified 2-Pass GPU Pipeline**: `vof1_mules_limiters:1,vof2_mules_advance:1` (`2` Metal compute dispatches per advection step, `7` floats = `28` bytes/cell)
- **Domain & Exact Solenoidal Deformation Field**: $[0, 1]^3$ with sphere radius $R = 0.15$ centered at $(0.35, 0.35, 0.35)$ (`64`-point subcell quadrature), discrete edge-streamfunction Stokes face fluxes ($\max |\nabla_h \cdot \boldsymbol{\phi}_0| < 10^{-15}$), time-reversing period $T = 1.5$ ($\cos(\pi t / T)$)
- **$64^3$ 20-Step (`40`-Dispatch) C99 `-O3` vs. Apple M1 Metal GPU Parity (archived v1)**: `max |diff(alpha)| = 3.171e-05` (`max_all_fields_diff = 1.0` on auxiliary scratch limiter slots `r_plus`/`r_minus` at degenerate `0/0` uniform-phase cells), single-core GPU speedup **`34.64×`**

## 2. Grid-Convergence & Ablation Matrix ($64^3 = 262\text{k} \to 96^3 = 885\text{k} \to 128^3 = 2.10\text{M}$ 3D Cells)

| VOF Advection Scheme | $E_1(64^3)$ | $E_1(96^3)$ | $E_1(128^3)$ | Rel. $E_1(128^3)$ | Order $p_{\text{fit}}$ | $128^3$ Thickness (cells) | $128^3$ Diffuse Cells | $128^3$ $\Delta V / V_0$ | $128^3$ MDUPS (`MCUPS`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1st-Order Donor Upwind** | `1.5585e-02` | `1.3457e-02` | `1.2017e-02` | `85.00%` | `0.37` | `16.30` | `75,497` | `-7.45e-08` | `235.5` (`117.8`) |
| **2nd-Order Van Leer TVD + 2-Pass MULES** | `5.9399e-03` | `4.4614e-03` | `3.6855e-03` | `26.07%` | `0.69` | `5.88` | `27,262` | `-4.20e-07` | `235.8` (`117.9`) |
| **1D-Axis Weller + 2-Pass MULES** | `2.6972e-03` | `2.1588e-03` | `1.7389e-03` | `12.30%` | `0.63` | `1.14` | `5,284` | `-2.00e-06` | `235.8` (`117.9`) |
| **3D Iso-Normal Weller + 2-Pass MULES** | `2.0339e-03` | `1.7505e-03` | `1.6777e-03` | `11.87%` | `0.28` | `1.22` | `5,663` | `-1.66e-06` | `235.5` (`117.8`) |
| **3D CICSAM (Hyper-C/UQ) + 2-Pass MULES ($\text{CFL}=0.60$)** | `1.5545e-03` | `1.2982e-03` | `1.2164e-03` | `8.60%` | `0.36` | `1.08` | `5,016` | `-5.39e-07` | `235.9` (`118.0`) |
| **3D CICSAM + 2-Pass MULES (`3×` Sub-Cycled, $\text{CFL}=0.20$)** | **`1.0136e-03`** | **`7.4733e-04`** | **`6.1042e-04`** | **`4.32%`** | **`0.73`** | **`0.64`** | **`2,958`** | **`-1.85e-06`** | **`235.1` (`39.2`)** |

### Key Numerical Findings
1. **Eliminating Single-Pass `1/6` Flux Clipping via Exact 2-Pass Zalesak-MULES**: Splitting MULES into Pass 1 (`@vof1_mules_limiters` computing donor base $a_{\text{low}}$ and multidimensional cell allowances $R^+, R^-$) and Pass 2 (`@vof2_mules_advance` applying symmetric face limiters $\lambda_f = \min(R^-_{\text{donor}}, R^+_{\text{acceptor}})$) allows full 3D Courant numbers without clipping advective face fluxes, keeping $\alpha \in [0.0000, 1.0000]$ strictly bounded and conserving float32 volume to $|\Delta V / V_0| \le 2.0 \times 10^{-6}$ across up to **`3,840` GPU dispatches (`8.05 Billion` 3D sub-kernel cell dispatches)**.
2. **3D CICSAM + Sub-Cycling Cuts Shape Error `19.7×` vs. Upwind & `6.0×` vs. Van Leer TVD**: At $128^3 = 2,097,152$ cells, 3D CICSAM (`Hyper-C` / `ULTIMATE-QUICKEST` blended by 3D isotropic orientation $\gamma_f = \min(1, 1.5 n_{f,d}^2)$) with $3\times$ sub-cycling (`nAlphaSubCycles = 3`, $\text{CFL}_{\max} = 0.20$) reduces unsplit transverse corner-transport phase error $\frac{\Delta t}{2} u_i u_j \alpha_{x_i x_j}$, doubling convergence rate from $p = 0.36 \to \mathbf{0.73}$ and recovering the severely spiraled $t = T/2$ 3D pancake sheet to **`4.32%` relative $L_1$ error** with **`2,958` diffuse cells (`0.14%` of the 2.10M-cell mesh, `0.64`-cell equivalent thickness)** vs. `75,497` diffuse cells (`16.30` cells thick) for Donor Upwind.
