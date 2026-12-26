# High-Resolution 3D VOF Grid-Convergence & 6-Configuration Ablation (`lam_vof/vof3d.{lam,lay}`)

> **Provenance & freshness note:** The algebraic CICSAM/MULES rows (`1..6`) in `convergence_results.json` were recorded on `2026-12-12`, and the **3D Geometric PLIC (`MYC + Weymouth-Yue`)** row (`vof4_plic_xyz`/`vof4_plic_zyx`) was recorded live on Apple Metal GPU on `2026-12-26` under Laminate v2 (`lam @ 9ec4357`).

## 1. Laminate Corpus & Benchmark Configuration — 3D LeVeque (1996) Swirling Sphere
- **Current Laminate v2 Source**: `lam_vof/vof3d.lam` + `lam_vof/vof3d.lay` (`5` checked entrypoints: `vof1_mules_limiters`, `vof2_mules_advance`, `@grad vof3_evolve_two_level_f64`, `vof4_plic_xyz`, `vof4_plic_zyx`, sharing `stdlib/vof.{lam,lay}`; passes `lam check -all -strict-perf -backend all`)
- **Unified Algebraic MULES Pipeline**: `vof1_mules_limiters:1,vof2_mules_advance:1` (`7` floats = `28` bytes/cell)
- **Strang-Symmetric Geometric PLIC Pipeline**: `vof4_plic_xyz:1,vof4_plic_zyx:1` (`5` fused Metal compute dispatches per step with LCA dominator load-sinking skipping MYC/PLIC on pure `0/1` cells)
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
| **3D CICSAM + 2-Pass MULES (`3×` Sub-Cycled, $\text{CFL}=0.20$)** | `1.0136e-03` | `7.4733e-04` | `6.1042e-04` | `4.32%` | `0.73` | `0.64` | `2,958` | `-1.85e-06` | `235.1` (`39.2`) |
| **3D Geometric PLIC (`MYC + Weymouth-Yue`, Strang `XYZ/ZYX`)** | **`2.5515e-04`** | **`1.2578e-04`** | **`8.5221e-05`** | **`0.60%`** | **`1.59`** | **`0.77`** | **`3,575`** | **`-3.96e-06`** | **`5,280.6` (`1,056.1`)** |

### Key Numerical Findings
1. **3D Geometric PLIC (MYC + Conservative Weymouth–Yue, Issue #178 Phase 1) Cuts Shape Error `7.16×` vs. `3×` Sub-Cycled CICSAM & Meets All `A1_vof_advection` Targets (`4/4`)**: Reconstructing sharp piecewise-linear planes via 2-pass Mixed Youngs–Centered (MYC) normals and cancellation-free Scardovelli–Zaleski (2000) unit-cube volume inversion (`stdlib/vof.{lam,lay}`), paired with Strang-symmetric `XYZ/ZYX` Weymouth–Yue split advection, cuts $128^3$ relative $L_1$ error from `4.32%` down to **`0.60%`** (`8.522e-5`), doubles convergence order from `p = 0.73` to **`p = 1.59`** (`>= 1.0`), keeps interface thickness **`0.77` cells** (`<= 1.0`), conserves volume to **`-3.96e-6`** (`<= 1e-3`), and runs in **`1.27 s`** on `2.10M` cells (`1,056 MCUPS` / `5,281 MDUPS`, `5` GPU dispatches/step via LCA load-sinking).
1. **Eliminating Single-Pass `1/6` Flux Clipping via Exact 2-Pass Zalesak-MULES**: Splitting MULES into Pass 1 (`@vof1_mules_limiters` computing donor base $a_{\text{low}}$ and multidimensional cell allowances $R^+, R^-$) and Pass 2 (`@vof2_mules_advance` applying symmetric face limiters $\lambda_f = \min(R^-_{\text{donor}}, R^+_{\text{acceptor}})$) allows full 3D Courant numbers without clipping advective face fluxes, keeping $\alpha \in [0.0000, 1.0000]$ strictly bounded and conserving float32 volume to $|\Delta V / V_0| \le 2.0 \times 10^{-6}$ across up to **`3,840` GPU dispatches (`8.05 Billion` 3D sub-kernel cell dispatches)**.
2. **3D CICSAM + Sub-Cycling Cuts Shape Error `19.7×` vs. Upwind & `6.0×` vs. Van Leer TVD**: At $128^3 = 2,097,152$ cells, 3D CICSAM (`Hyper-C` / `ULTIMATE-QUICKEST` blended by 3D isotropic orientation $\gamma_f = \min(1, 1.5 n_{f,d}^2)$) with $3\times$ sub-cycling (`nAlphaSubCycles = 3`, $\text{CFL}_{\max} = 0.20$) reduces unsplit transverse corner-transport phase error $\frac{\Delta t}{2} u_i u_j \alpha_{x_i x_j}$, doubling convergence rate from $p = 0.36 \to \mathbf{0.73}$ and recovering the severely spiraled $t = T/2$ 3D pancake sheet to **`4.32%` relative $L_1$ error** with **`2,958` diffuse cells (`0.14%` of the 2.10M-cell mesh, `0.64`-cell equivalent thickness)** vs. `75,497` diffuse cells (`16.30` cells thick) for Donor Upwind.

---

## 3. Differentiable Smooth VOF Interface Compression (`@grad vof3_evolve_two_level_f64`, Issue #22 Phase 4)

Upgraded `vof3_evolve_two_level_f64` (`lam_vof/vof3d.lay`) to share the precision-polymorphic `[T: Float]`, $C^\infty$-smooth cut-cell VOF transport and algebraic interface compression operators in `stdlib/cutcell.lay`:
- **Boundary-Aware Smoothed Normal (`cutVofNormal`)**: Computes $\hat{\mathbf{n}} = \nabla_{ap}\alpha / \sqrt{|\nabla_{ap}\alpha|^2 + \epsilon_n^2}$ ($\epsilon_n = 10^{-4}/\Delta x$) using cut-cell face apertures `ap` and fluid-domain gradient normalization `cutGradScale(fm, dims)` so walls, atmosphere boundaries, and immersed cut cells create zero spurious normals.
- **Conservative $C^\infty$ Donor–Acceptor Compressive Flux (`cutVofCompressFaceFlux`, `cutVofAdvectCompressStep`)**: Evaluates symmetric face fluxes $F_{L\to R} = c_\alpha \big(v_c^+ p_+(\alpha_L) p_+(1-\alpha_R) + v_c^- p_+(\alpha_R) p_+(1-\alpha_L)\big)$ with $v_c = |\mathbf{u}_f|_{\text{smooth}} \cdot \tfrac{1}{2}(n_L + n_R)$, $|\mathbf{u}_f|_{\text{smooth}} = \sqrt{u_{fx}^2 + u_{fy}^2 + u_{fz}^2 + 10^{-12}}$, and $p_+(x) = \text{cutPosSmooth}(x)$, weighted by cut-cell apertures `ap`. Strictly bounded in $[0, 1]$ under CFL without hard clamping, exact zero on sharp 1-cell jumps and uniform fields, and recovers pure smooth-upwind identically when `cAlphaSmooth == 0.0`.
- **Verification**:
  - **Multi-Backend Parity**: `3/3` PASS on `lam check -all -backend all` (VM + C99 + `c-emu` `df64` + Apple Metal GPU) with active `cAlphaSmooth = 0.85`, plus clean `lam compile -target swift` Swift 6 typecheck.
  - **Exhaustive G4 `@grad` AD**: `599/599` coordinates PASS (`med_rel = 0.00e+00`, `max_rel = 1.03e-07` vs `1e-4` G4 gate), differentiating directly through `cutVofAdvectCompressStep` and `cAlphaSmooth`.
  - **40-Step Closed-Box Solenoidal Vortex Conservation (`scripts/validate_seakeeping_fsi.py` Test 6A)**: Both `cAlphaSmooth = 0.0` and `cAlphaSmooth = 1.0` conserve discrete open-fluid water volume to $|\Delta V / V_0| = 0.00 \times 10^0 < 10^{-3}$ (`V1` gate).
