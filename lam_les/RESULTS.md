# 3D GPU Hybrid Regularized `D3Q19` LBM + Switchable Vreman (2004) & WALE (1999) Algebraic LES (`lam_les/`)

> **Provenance & freshness note:** `tgv_validation_results.json` and `tandem_wake_results.json` below were recorded on **`2026-12-13` under the archived Laminate v1 compiler/sources**, prior to the v2 rewrite (`2026-12-16`), the addition of the 4 SDF cut-cell kernels (`les0_sdf_two_level_{geom,craft_geom}`, `les4_sdf_d3q19_les_step`, `les5_sdf_diagnostics`), and the archiving of `urans.{lam,lay}` to `archive/lam_urans/` (PR #201). Current Laminate v2 source counts, `lbm_sdf` cut-cell validation, and ASME V&V 20 A3 3-grid TGV solution verification are documented in Sections 1 and 4 below; current `96×48×48` timings are noted in Section 3A.

## 1. Current Laminate v2 Source & Verification Ledger (`lam_les/les.{lam,lay}`)

| Metric | Value |
|---|---|
| Current Laminate v2 Source Size | **`342` non-blank, non-comment SLOC** (`384` total lines: `les.lam` `56` SLOC / `71` lines + `les.lay` `286` SLOC / `313` lines, importing `stdlib.{core,vec,lbm,turbulence,stencil3d,sdf_brick,sdf_foil}`) |
| Active Kernels (`5` entrypoints) | `2` uniform staircase kernels (`les4_d3q19_les_step`, `les5_flow_diagnostics`) + `3` two-level SDF cut-cell + Spalding wall-model kernels (`les0_sdf_two_level_craft_geom`, `les4_sdf_d3q19_les_step`, `les5_sdf_diagnostics`) |
| Memory Footprint per Step | `19` D3Q19 streaming reads + `18` neighbor velocity reads + `1` `bc` read + `23` state writes = `244 B`/cell logical R+W (uniform `les4`), `0` local array spills |
| Multi-Backend Verification (`lam_les/problems.json`) | **`5/5` entrypoints PASS** `lam check -all -backend all` across VM, IEEE C99 (`-O3`), and live Apple Silicon Metal GPU |
| Superseded URANS Comparison Baseline | Historical `urans.{lam,lay}` referenced in the v1 TGV and tandem-wake tables below was retired and removed |

### Key Algorithmic & `float32`-Stability Innovations
1. **Scale-Normalized Vreman (2004) & WALE (1999) Tensor Invariants (`0` PDE Transport, `0` Wall Distance $d_w$)**:
   In low-Mach LBM lattice units ($U_0 \approx 0.08$, $\lvert\nabla \mathbf{u}\rvert \sim 10^{-3}\text{–}10^{-5}$), raw WALE powers $(S_{ij}S_{ij})^{5/2} \sim 10^{-15}\text{–}10^{-25}$ underflow or collide with fixed denominator epsilons in IEEE `float32`. Factoring $\alpha_{ij} = \partial_i u_j = a_0 \hat{\alpha}_{ij}$ by $a_0 = \sqrt{\alpha_{ij}\alpha_{ij} + 10^{-24}}$ renders all tensor invariants strictly dimensionless and $\mathcal{O}(1)$ ($\hat{B}_\beta, \hat{S}_2, \hat{D}_4 \in [0, 1]$) using only `sqrt` (`0` transcendental `pow` calls):
   $$\nu_{\text{sgs}} = a_0 \left( c_{\text{vreman}} \sqrt{\hat{B}_\beta} + c_{\text{wale}} \frac{\hat{D}_4 \sqrt{\hat{D}_4}}{\hat{S}_2^2 \sqrt{\hat{S}_2} + \hat{D}_4 \sqrt{\sqrt{\hat{D}_4}} + 10^{-12}} \right)$$
   Both invariants vanish **identically** ($\nu_{\text{sgs}} = 0.0$) in pure 2D planar laminar shear ($\partial_y u_x = \dot{\gamma}$) without requiring any analytical wall-distance array $d_w$ (`geom_grid` shrinks by `50%` from `(bc, dw)` in `urans.lam` to scalar `bc`).
2. **Jacob–Malaspinas–Sagaut (2018) Hybrid Regularized Hermite `D3Q19` Collision (`les4_d3q19_les_step` / `les4_sdf_d3q19_les_step`)**:
   Reuses the already-loaded 6-neighbor central-difference velocity gradient $\alpha_{ij}$ (`0` extra memory loads) to blend projected second-order non-equilibrium LBM stress $\Pi_{\alpha\beta}^{\text{neq,LBM}}$ with Chapman–Enskog strain stress $\Pi_{\alpha\beta}^{\text{FD}} = -\rho(\tfrac{1}{6} + \nu_0 + \nu_{\text{sgs}})(\alpha_{\alpha\beta} + \alpha_{\beta\alpha})$ via $\sigma_{\text{hrr}} = 0.98$, suppressing high-$Re$ ($Re = 10^5\text{–}10^6$) acoustic checkerboard dispersion without damping resolved vortices.

---

## 2. Phase 1 Gold-Standard Turbulence Validation — 3D Taylor–Green Vortex Breakdown at $Re = 1600$ (`lam_les/tgv_validation_results.json`)

- **Setup (`lamx validate run les_tgv`, [`crates/lam-validate/src/les_tgv.rs`](../crates/lam-validate/src/les_tgv.rs))**: Periodic $[0, 2\pi)^3$ cube at $Re = U_0 L / \nu_0 = 1600$ ($U_0 = 0.08$, $\text{Ma} = 0.1386$) initialized with exact Chapman–Enskog consistent non-equilibrium stress $f_i(0) = f_i^{\text{eq}}(\rho_0, \mathbf{u}_0) + (1 - \omega_0)f_i^{(1)}(\boldsymbol{\Pi}^{(1)}_0)$. All four closures (`sa_urans`, `hrr_nosgs`, `vreman_les`, `wale_les`) are stepped to matched convective checkpoints $t^*_k = 0.5 k$ ($k = 0, \dots, 32$, $33$ matched $E_k$ checkpoints across $t^* \in [0, 15.9986]$) on **both** `64³ = 262,144` cells (`2,037` steps) and `128³ = 2,097,152` cells (`4,074` steps = **`48.23M` DOFs/step** = **`8.54 Billion` 3D lattice cell updates**/run).
- **Reproducible `256³`-Equivalent Spectral DNS Reference (`scripts/gen_tgv_dns_ref.py` → `lam_les/tgv_dns_re1600_ref.json`)**: `256³`-equivalent ($[0, \pi]^3$ $M = 128^3$ Brachet et al. 1983 reflection-symmetric cosine/sine basis) `float64` Integrating-Factor RK4 Navier–Stokes DNS with Orszag `2/3`-rule dealiasing ($k_{\max} = 85$, $\Delta t^* = 0.02083$), reaching peak vortex-reconnection dissipation **`-dE_k/dt* = 0.01279`** ($2\nu\mathcal{E} = 0.01283$, max spectral energy-balance residual `5.2e-5`) across **`t* = 8.75–9.00`**—within **`+1.5%`** of the published $512^3$ spectral DNS peak (`0.0126` at $t^* \approx 9.0$ in van Rees et al. 2011 / NASA HiOCFD Case C3.3).

| Grid & Turbulence Closure (`33` matched $t^* \in [0, 16]$ pts) | M1 GPU Step Time | Throughput (`MLUPS`) | Logical R+W Bandwidth (`%` of `68.25 GB/s` M1 DRAM) | C99 vs. Metal Parity | Peak Dissipation $-\mathrm{d}E_k/\mathrm{d}t^*$ ($t^*_{\text{peak}}$) | $E_k(t^*)$ RMSE vs. DNS *(Same-Grid Ratio vs. SA)* | $-\mathrm{d}E_k/\mathrm{d}t^*$ RMSE vs. DNS *(Same-Grid vs. SA)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`256³`-Equiv. Spectral DNS (`f64` Ref.)** | — | — | — | — | **`0.01279` (`8.75`)** | `0.00000` | `0.00000` |
| **`64³` SA-URANS (`urans.lam`, `2,037` st)** | `1.0188 ms` | `257.32` | `49.40 GB/s` (`72.4%`) | `3.28e-7` (`25` st) | `0.01938` (`6.00`, **`+52%` early spike**) | `0.02892` (`1.0×`) | `0.00596` (`1.0×`) |
| **`64³` HRR Implicit-LES (`C=0`, `2,037` st)** | `1.0729 ms` | `244.34` | `59.62 GB/s` (`87.4%`) | — | `0.01164` (`8.50`) | **`0.00379` (`7.6× <` `64³` SA)** | **`0.00096` (`6.2× <` `64³` SA)** |
| **`64³` Vreman-LES (`C_v=0.036`, `2,037` st)** | `1.0668 ms` | **`245.72`** | **`59.96 GB/s` (`87.8%`)** | **`2.98e-7`** (`25` st) | `0.01133` (`8.50`, matches DeBonis `64³` `0.0112`) | `0.00648` (**`4.5× <` `64³` SA**) | `0.00159` (**`3.8× <` `64³` SA**) |
| **`64³` WALE-LES (`C_w=0.325`, `2,037` st)** | `1.0686 ms` | **`245.32`** | **`59.86 GB/s` (`87.7%`)** | **`2.98e-7`** (`25` st) | `0.01130` (`8.50`) | `0.00594` (**`4.9× <` `64³` SA**) | `0.00145` (**`4.1× <` `64³` SA**) |
| **`128³` SA-URANS (`urans.lam`, `4,074` st)** | `12.4011 ms` | `169.11` | `32.47 GB/s` (`47.6%`) | `2.38e-7` (`5` st) | `0.01913` (`6.50`, **`+50%` early spike**) | `0.02858` (`1.0×`, *grid-insensitive*) | `0.00587` (`1.0×`) |
| **`128³` HRR Implicit-LES (`C=0`, `4,074` st)** | `11.7629 ms` | `178.29` | `43.50 GB/s` (`63.7%`) | — | `0.01156` (`8.50`) | **`0.00112` (`25.6× <` `128³` SA)** | **`0.00048` (`12.1× <` `128³` SA)** |
| **`128³` Vreman-LES (`2.10M` cells, `4,074` st)** | **`11.7583 ms`** | **`178.36`** | **`43.52 GB/s` (`63.8%`)** | **`2.09e-7`** (`5` st, `48.2M` floats) | **`0.01167` (`8.50`)** | **`0.00174` (`16.5× <` `128³` SA)** | **`0.00076` (`7.7× <` `128³` SA)** |
| **`128³` WALE-LES (`2.10M` cells, `4,074` st)** | **`11.7583 ms`** | **`178.36`** | **`43.52 GB/s` (`63.8%`)** | **`2.09e-7`** (`5` st, `48.2M` floats) | **`0.01170` (`8.50`)** | **`0.00167` (`17.1× <` `128³` SA)** | **`0.00074` (`7.9× <` `128³` SA)** |

- **Physical Takeaways & Caveats**:
  1. **No-SGS HRR Beats Both Explicit SGS Closures on Both Grids**: On wall-free periodic $Re = 1600$ TGV, `hrr_nosgs` (`C = 0`, where $\sigma_{\text{hrr}} = 0.98$ supplies mild numerical regularization) achieves the **lowest $E_k$ and $-\mathrm{d}E_k/\mathrm{d}t^*$ RMSE on both `64³` (`0.00379` vs. `0.00594–0.00648`) and `128³` (`0.00112` vs. `0.00167–0.00174`)**. Adding explicit `Vreman` or `WALE` subgrid viscosity slightly degrades TGV accuracy relative to `hrr_nosgs` on both meshes, though all three converge toward DNS on `128³`.
  2. **The `"16.5×–17.1×"` Ratio Is Relative Only to the Archived Simplified SA-URANS Baseline (Unsuitable for TGV)**: Transported 1-equation `SA-URANS` (archived under `archive/lam_urans/`, PR #201; the v1 baseline used strain-magnitude production $|S|$ rather than vorticity and a simplified `fw = 2r/sqrt(3+r^2)` surrogate with fixed macro length scale $d_w = L_{\text{ref}}$) is a wall-bounded RANS closure, not an appropriate model for periodic decaying TGV turbulence. Refining `64³ → 128³` leaves its premature eddy-viscosity spike ($t^* = 6.0\text{–}6.5$) unchanged (`0.02892 → 0.02858`), so the `4.5×–4.9×` (`64³`) and `16.5×–17.1×` (`128³`) headline ratios reflect how poorly that SA baseline fits TGV rather than SGS superiority over no-SGS HRR. Explicit `Vreman`/`WALE` SGS dissipation is targeted at higher-$Re$ ($Re = 10^5\text{–}10^6$) immersed-solid shear layers (Section 3).

---

## 3. Phase 2 Marine Hydrofoil Tip-Vortex Wake & Tandem Aft-Stabilizer Calibration for `Chine` (`lam_les/tandem_wake_results.json`)

- **Runner (`lamx validate run les_tandem --bench-gpu`, [`crates/lam-validate/src/les_tandem.rs`](../crates/lam-validate/src/les_tandem.rs))**: Reproduces Phases 2A–2C natively on Metal GPU or C99 CPU and emits `lam_les/tandem_wake_results.json`.

### 3A. `221,184`-Cell ($96 \times 48 \times 48, Re = 10^6, \alpha = 14^\circ$, `SPEED_SPONGE_RATE = 0.28`) 1-to-1 Throughput & Background $\nu_t$ Comparison

> **Compiler-version note:** The tables below preserve the original Laminate v1 (`les.lam` / `urans.lam`) benchmark sweep (`0.79 ms/step` LES, `0.70 ms/step` URANS). With the current Laminate v2 compiler (`les.lay` / `urans.lay`, `laminate` `0fa959e`), `96×48×48` Apple M1 Metal step times measure **`0.89 ms/step`** (`248.5 MLUPS`, `60.6 GB/s` = `88.8%` M1 DRAM) for LES and **`0.85 ms/step`** (`260.2 MLUPS`, `50.0 GB/s` = `73.2%` M1 DRAM) for URANS.

| Solver (`96×48×48 = 221,184` cells, `1,800` steps, Laminate v1 baseline) | 1-Core C99 `-O3` | Apple M1 Metal GPU | GPU Throughput (`MLUPS`) | Logical Bandwidth (`vs. 68.25 GB/s` DRAM) | 25-Step C99/Metal Parity | Domain-Mean $\nu_t / \nu_0$ (Peak) |
|---|---:|---:|---:|---:|---:|---:|
| **`urans.lam` (`SA-URANS`, `20` f32/cell)** | `11.79 ms/step` | `0.6967 ms/step` (`1.25 s`) | `317.48 MLUPS` (`16.9×` C99) | `60.96 GB/s` (`89.3%`) | `4.47e-7` | `1,732.8×` (`7,993.8×`) |
| **`les.lam` (`Vreman-LES`, `23` f32/cell)** | `14.58 ms/step` | **`0.7889 ms/step` (`1.42 s`, `+13.2%`)** | **`280.36 MLUPS` (`18.5×` C99)** | **`68.41 GB/s` (`100.2%`, SLC-assisted)** | **`6.26e-7`** | **`65.6×` (`26.4× <` SA)** (`1,005.5×`) |
| **`les.lam` (`WALE-LES`, `23` f32/cell)** | `14.53 ms/step` | **`0.7902 ms/step` (`1.42 s`, `+13.4%`)** | **`279.92 MLUPS` (`18.4×` C99)** | **`68.30 GB/s` (`100.1%`, SLC-assisted)** | **`5.96e-7`** | **`34.7×` (`49.9× <` SA)** (`2,588.1×`) |

### 3B. Time-Averaged `331,776`-Cell ($144 \times 48 \times 48, Re = 10^5, \alpha = 8^\circ$, `WAKE_SPONGE_RATE = 0.08`) Tip-Vortex Evolution vs. `Chine` Potential Wake

> **Aerodynamic lift caveat (important):** On this coarse `C = 22` cells/chord staircase bounce-back mesh without wall functions, the NACA 4415 main foil at $\alpha = 8^\circ$ produces **severely under-predicted lift**: **`C_L ≈ 0.098–0.099` in Vreman/WALE LES and `0.296` in SA-URANS** (far below realistic NACA 4415 lift at $8^\circ$). Because tip-vortex circulation and downwash scale with wing lift, the wake and tandem-stabilizer figures in §3B–3C below are **qualitative coarse-grid diagnostics drawn from an under-lifting flow**, not calibrated aerodynamic truth.

All `144 × 48 × 48` wake and tandem runs use a gentler `WAKE_SPONGE_RATE = 0.08` across the 10-cell outlet buffer (`ix ≥ nx - 10`), advance **`2,000` spin-up steps** (`7.73 C` flow-throughs), and **time-average** 3D `(rho, u, nu_t)` fields and forces over **`24` snapshots spanning `600` late steps** (`steps 2,025..2,600` = `2.32` main-foil chords / `4.25` stabilizer chords). Port and starboard tip-vortex filaments are tracked plane-by-plane ($\Delta x = 1$ cell) via 2D $Q_{yz}$ swirling strength with unconstrained `3×3` local-maximum, circulation-retention ($\ge 35\%$ of `0.5 C`), and port/starboard symmetry validation across wide radial bins $r \in [0.75, 13.5]$ cells (`0` upper-bin hits), enforcing a **`2.0`-cell (`0.091 C`) central-difference resolution floor** whenever raw core radii fall below `2` lattice cells:

| Model (`144×48×48`, `2,000 + 600` steps) | Tracked Aft Stations ($2.0\text{–}3.5\thinspace C$) | Core $(\nu_t/\nu_0)_{\text{core}}$ ($2.0\text{–}3.5\thinspace C$ Tracked) | Resolved Core Radius $r_c / C$ ($2.0\text{–}3.5\thinspace C$) | Vortex Span Fraction $2\lvert y_c - y_{\text{mid}}\rvert / b$ ($2.0\text{–}3.5\thinspace C$) | Stabilizer Downwash $\varepsilon_{\text{stab}}$ ($2.0\text{–}3.5\thinspace C$ Mean ± Std) | Dynamic-Pressure Ratio $\eta_q$ ($2.0\text{–}3.5\thinspace C$) |
|---|---:|---:|---:|---:|---:|---:|
| **`SA-URANS` (`urans.lam`)** | `4 / 4` (`9/9` total) | `404.0×–551.1×` (mean `481.5×`) | `0.256–0.324` (`5.63–7.13` cells, **`2.4×` bloat** vs. `0.25 C`) | `0.698–0.819` (mean **`0.751`**) | `5.01° ± 0.72°` (`4.32°–6.09°`) | `0.902` (`0.825–0.948`) |
| **`Vreman-LES` (`les.lam`)** | `1 / 4` (`5/9`, coherent to `2.0 C`)\* | **`6.4×` (`75× <` SA)** | **`≤ 0.091`** *(grid-limited, `≥ 2.8×–3.6×` < SA)* | **`0.746`** *(at `2.0 C`; `0.768–0.946` over `0.25–1.5 C`)* | **`2.49° ± 0.50°`** (`1.97°–3.18°`) | **`0.883`** (`0.830–0.923`) |
| **`WALE-LES` (`les.lam`)** | `2 / 4` (`2.0 C` & `3.0 C`)\* | **`4.5×–6.4×` (mean `5.5×`, `88× <` SA)** | **`≤ 0.091`** *(`1.75–2.00` raw cells, `≥ 2.8×–3.6×` < SA)* | **`0.618–0.749`** (mean **`0.684`**) | **`2.36° ± 0.50°`** (`1.83°–2.91°`) | **`0.897`** (`0.846–0.943`) |
| **`Chine` Potential Wake (`froude.lam`)** | `4 / 4` *(analytic)* | `0` *(inviscid)* | `0.100` *(fixed `rCore`)* | `1.000` *(unrolled straight tips)* | `1.69°` (`1.68°–1.71°`, circulation-matched) | `1.000` |

*\*Note on coarse-grid LES far-wake meandering: At `C = 22` cells/chord without wall functions, no-slip staircase bounce-back yields lower LES main-foil lift (`CL_main ≈ 0.098–0.099` vs. `0.296` in SA-URANS) and `≤ 2`-cell vortex cores whose unsteady meandering past `2.0–2.5 C` lowers time-averaged $Q_{yz}$ swirling strength below the `0.35 U_inf/C` coherence threshold on untracked stations, while stabilizer-plane mean downwash remains well-converged (`2.36°–2.49° ± 0.50°`) across all four `2.0–3.5 C` stations.*

### 3C. Time-Averaged Paired Tandem Main Foil + Aft Stabilizer (`x_stab - x_TE = 3.0 C`, $b_{\text{stab}} = 0.65\thinspace b, \alpha_{\text{stab}} = +6^\circ$)

| Configuration (`144×48×48`, `24` samples over `steps 2,025..2,600`) | Main Foil $C_L$ (Mean ± Std) | Aft Stabilizer $C_{L,\text{stab}}$ (Mean ± Std) | Mean Downwash Lift Reduction vs. Isolated | Aft Stabilizer $C_{D,\text{stab}}$ (Mean ± Std) |
|---|---:|---:|---:|---:|
| **Isolated Aft Stabilizer (`WALE-LES`, no main foil)** | — | **`+0.1870 ± 0.0066`** | `0.0%` *(reference)* | `0.2039 ± 0.0007` |
| **Tandem `SA-URANS` (`urans.lam`)** | `0.2535 ± 0.0309` | `+0.1265 ± 0.1258` | **`-32.4%`** | `0.3235 ± 0.0200` (**`+58.7%` viscous wake drag**) |
| **Tandem `Vreman-LES` (`les.lam`)** | `0.0973 ± 0.0087` | **`+0.1251 ± 0.0934`** | **`-33.1%`** | **`0.2039 ± 0.0120` (`0.0%` spurious drag bloat)** |
| **Tandem `WALE-LES` (`les.lam`)** | `0.0971 ± 0.0092` | **`+0.1332 ± 0.0862`** | **`-28.8%`** | **`0.2008 ± 0.0129` (`-1.5%`)** |

**Qualitative Takeaways & Scope Limits:**
1. **Core Diffusion vs. SA-URANS**: Unclipped radial profiles confirm that `SA-URANS`'s `r_c / C = 0.256–0.324` (`5.6–7.1` cells) core bloat across $2.0\text{–}3.5\thinspace C$ is driven by `~480×` eddy-viscosity flooding inside rotational vortex cores. Under `Vreman-LES` and `WALE-LES` (`5.5×–6.4×` core $\nu_t/\nu_0$, `75×–88×` lower than SA), tracked vortex cores remain at or below the `2.0`-cell (`0.091 C`) grid resolution floor (`≥ 2.8×–3.6×` tighter than SA-URANS).
2. **Inward Roll-Up & Under-Lifting Caveat**: Across tracked $2.0\text{–}3.5\thinspace C$ stations, trailing tip vortices contract inward to $2\lvert y_c - y_{\text{mid}}\rvert / b \approx 0.62\text{–}0.75$, producing `2.36°–2.49° ± 0.50°` aft-stabilizer mean downwash and `-28.8%` to `-33.1%` tandem stabilizer lift reduction (with `±0.086–0.093` unsteady RMS). However, because the coarse staircase main foil produces only `C_L ≈ 0.097–0.099` in LES (`0.25–0.30` in SA) for NACA 4415 at $\alpha = 8^\circ$, quantitative calibration of `Chine`'s wake model requires a finer/wall-modeled or immersed-boundary hydrofoil simulation that recovers physical foil lift.

---

## 4. Two-Level SDF Cut-Cell LBM (`lbm_sdf`) & ASME V&V 20 A3 3-Grid TGV Solution Verification

- **Two-Level SDF Cut-Cell + Spalding Wall-Model Validation (`crates/lam-validate/src/lbm_sdf.rs`, `lamx validate run lbm_sdf --bench-gpu`)**: Exercises `les0_sdf_two_level_craft_geom`, `les4_sdf_d3q19_les_step`, and `les5_sdf_diagnostics` on immersed spheres, the H105 hydrofoil, and the Wigley brick. With passive `uTan1Target` tangential slip capping (PR #149), the earlier negative-drag anomaly on H105 is eliminated (`C_D: -0.0229 → +0.0225`, `L/D = 7.44`, passing all strict verification gates; full EFD foil drag calibration remains open).
- **Formal 3-Grid Solution Verification (`scripts/validate_solution_verification.py`, PR #253, `4/4` MET)**: 3D Taylor–Green Vortex ($Re = 1600$, $t^* = 2.01$) across `16³ → 32³ → 64³` grids with Roache GCI uncertainty bounds ($E_4$):
  - Kinetic energy $E_k(64^3) = 0.1236$ vs. spectral DNS `0.1239` (**`-0.2%`**, target `±2%`, GCI **`±0.409%`**), 3-grid observed convergence order **$\tilde{p} = 2.141$** (`≥ 1.5` MET).
  - Resolved enstrophy $\mathcal{E}(64^3) = 0.5526$ vs. spectral DNS `0.5687` (**`-2.8%`**, target `±5%`, GCI **`±13.19%`**), 3-grid observed convergence order **$\tilde{p} = 1.347$** (`≥ 1.0` MET).
