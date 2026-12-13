# 3D GPU Hybrid Regularized `D3Q19` LBM + Switchable Vreman (2004) & WALE (1999) Algebraic LES (`lam_les/`)

## 1. Laminate Static & `W_dyn` Dynamic Cost Ledger (`lam_les/les.lam`)

| Metric | Value |
|---|---|
| Source Size | **`41` local non-blank SLOC** (`51` total lines, **`542` syntactic tokens** / `499` code tokens; imports `../stdlib/lbm.lam` & `../stdlib/turbulence.lam`) |
| Dictionary Words | **`26` local words + `90` reachable `stdlib` words = `116` words** (`23 [plumb]` sigil + `93 [comp]` words) |
| **Static Cost `L_static`** | **`703.35`** (`L_compute = 650.00` + `L_plumbing = 53.35`; expanded `2,513.25` = **`3.57×` dictionary static compression**; `@les4_d3q19_les_step` entrypoint `L_static = 5.80 → 1,209.50` = **`208.5×` expansion**) |
| **Dynamic Op Cost `W_dyn`** | **`623.69` ops/cell** on `@les4_d3q19_les_step` (`W_dyn_total = 1,618.92` across `@les1..@les5`) |
| Compiled Apple Metal Shader (`generated_les4_step.metal`) | **`999` lines of zero-spill Metal Shading Language** (`19` D3Q19 streaming reads + `18` neighbor velocity reads + `1` `bc` read + `23` state writes = `244 B`/cell logical R+W, `0` local array spills) |
| Multi-Backend Verification (`lam_les/problems.json`) | **`5/5` milestones (`13/13` 3D test cases) PASS** `./lam check -all -backend all` across VM, IEEE C99 (`-O3`), and live Apple M1 Metal GPU |

### Key Algorithmic & `float32`-Stability Innovations
1. **Scale-Normalized Vreman (2004) & WALE (1999) Tensor Invariants (`@les2_vreman_wale_sgs`, `0` PDE Transport, `0` Wall Distance $d_w$)**:
   In low-Mach LBM lattice units ($U_0 \approx 0.08$, $\lvert\nabla \mathbf{u}\rvert \sim 10^{-3}\text{–}10^{-5}$), raw WALE powers $(S_{ij}S_{ij})^{5/2} \sim 10^{-15}\text{–}10^{-25}$ underflow or collide with fixed denominator epsilons in IEEE `float32`. Factoring $\alpha_{ij} = \partial_i u_j = a_0 \hat{\alpha}_{ij}$ by $a_0 = \sqrt{\alpha_{ij}\alpha_{ij} + 10^{-24}}$ renders all tensor invariants strictly dimensionless and $\mathcal{O}(1)$ ($\hat{B}_\beta, \hat{S}_2, \hat{D}_4 \in [0, 1]$) using only `sqrt` (`0` transcendental `pow` calls):
   $$\nu_{\text{sgs}} = a_0 \left( c_{\text{vreman}} \sqrt{\hat{B}_\beta} + c_{\text{wale}} \frac{\hat{D}_4 \sqrt{\hat{D}_4}}{\hat{S}_2^2 \sqrt{\hat{S}_2} + \hat{D}_4 \sqrt{\sqrt{\hat{D}_4}} + 10^{-12}} \right)$$
   Both invariants vanish **identically** ($\nu_{\text{sgs}} = 0.0$) in pure 2D planar laminar shear ($\partial_y u_x = \dot{\gamma}$, verified in `@les2` test #2) without requiring any analytical wall-distance array $d_w$ (`geom_grid` shrinks by `50%` from `(bc, dw)` in `urans.lam` to scalar `bc`).
2. **Jacob–Malaspinas–Sagaut (2018) Hybrid Regularized Hermite `D3Q19` Collision (`@les3_hrr_d3q19_collide`)**:
   Reuses the already-loaded 6-neighbor central-difference velocity gradient $\alpha_{ij}$ (`0` extra memory loads) to blend projected second-order non-equilibrium LBM stress $\Pi_{\alpha\beta}^{\text{neq,LBM}}$ with Chapman–Enskog strain stress $\Pi_{\alpha\beta}^{\text{FD}} = -\rho(\tfrac{1}{6} + \nu_0 + \nu_{\text{sgs}})(\alpha_{\alpha\beta} + \alpha_{\beta\alpha})$ via $\sigma_{\text{hrr}} = 0.98$, suppressing high-$Re$ ($Re = 10^5\text{–}10^6$) acoustic checkerboard dispersion without damping resolved vortices.

---

## 2. Phase 1 Gold-Standard Turbulence Validation — 3D Taylor–Green Vortex Breakdown at $Re = 1600$ (`lam_les/tgv_validation_results.json`)

- **Setup**: Periodic $[0, 2\pi)^3$ cube at $Re = U_0 L / \nu_0 = 1600$ ($U_0 = 0.08$, $\text{Ma} = 0.1386$) initialized with exact Chapman–Enskog consistent non-equilibrium stress $f_i(0) = f_i^{\text{eq}}(\rho_0, \mathbf{u}_0) + (1 - \omega_0)f_i^{(1)}(\boldsymbol{\Pi}^{(1)}_0)$ across $t^* \in [0, 16]$ (`2,048` steps on `64³ = 262,144` cells; `4,096` steps on `128³ = 2,097,152` cells = **`48.23M` DOFs/step** = **`8.59 Billion` 3D lattice cell updates**).
- **Spectral DNS Reference (`lam_les/tgv_dns_re1600_ref.json`)**: `128³` `float64` Fourier pseudo-spectral RK4 Navier–Stokes reference (`36`th-order Hou–Li dealiasing, $\Delta t^* = 0.0625$), reaching peak vortex-reconnection dissipation **`-dE_k/dt* = 0.01355`** (`2\nu\mathcal{E} = 0.01346`, `0.6%` spectral energy closure) at **`t* = 9.00`** (matching van Rees et al. 2011 / NASA HiOCFD Case C3.3).

| Grid & Turbulence Closure | M1 GPU Step Time | Throughput (`MLUPS`) | Logical R+W Bandwidth (`%` of `68.25 GB/s` M1 DRAM) | C99 vs. Metal Parity | Peak Dissipation $-\mathrm{d}E_k/\mathrm{d}t^*$ ($t^*_{\text{peak}}$) | $E_k(t^*)$ RMSE vs. Spectral DNS | $-\mathrm{d}E_k/\mathrm{d}t^*$ RMSE vs. DNS |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`128³` Spectral DNS (`f64` Ref.)** | — | — | — | — | **`0.01355` (`9.00`)** | `0.00000` | `0.00000` |
| **`64³` SA-URANS (`urans.lam`)** | `1.0185 ms` | `257.37` | `49.42 GB/s` (`72.4%`) | `3.58e-7` (`25` st) | `0.01942` (`6.03`, **`+43%` early spike**) | `0.02850` | `0.00593` |
| **`64³` HRR Implicit-LES (`C=0`)** | `1.0710 ms` | `244.75` | `59.72 GB/s` (`87.5%`) | — | `0.01166` (`8.55`) | `0.00332` | `0.00099` |
| **`64³` Vreman-LES (`C_v=0.036`)** | `1.0693 ms` | **`245.16`** | **`59.82 GB/s` (`87.6%`)** | **`2.98e-7`** (`25` st) | `0.01135` (`8.55`, matches DeBonis `64³` `0.0112`) | `0.00605` (**`4.7× <` SA**) | `0.00160` (**`3.7× <` SA**) |
| **`64³` WALE-LES (`C_w=0.325`)** | `1.0705 ms` | **`244.88`** | **`59.75 GB/s` (`87.5%`)** | **`2.98e-7`** (`25` st) | `0.01132` (`8.55`) | `0.00549` (**`5.2× <` SA**) | `0.00147` (**`4.0× <` SA**) |
| **`128³` Vreman-LES (`2.10M` cells)** | `11.7637 ms` | **`178.27`** | **`43.50 GB/s` (`63.7%`)** | **`2.09e-7`** (`5` st, `48.2M` floats) | **`0.01167` (`8.48`)** | **`0.00174` (`16.4× <` SA)** | **`0.00079` (`7.5× <` SA)** |
| **`128³` WALE-LES (`2.10M` cells)** | `11.7641 ms` | **`178.27`** | **`43.50 GB/s` (`63.7%`)** | — | **`0.01170` (`8.48`)** | **`0.00183` (`15.6× <` SA)** | **`0.00078` (`7.6× <` SA)** |

- **Physical Takeaway**: Transported `SA-URANS` treats smooth laminar 3D vortex stretching ($t^* \in [2, 6]$) as fully developed shear turbulence, causing runaway eddy-viscosity amplification that destroys kinetic energy `3` convective time units too early ($t^* = 6.03$). `Vreman-LES` and `WALE-LES` add only **`+5.0%` GPU step time** on `64³` while preserving the inviscid vortex-sheet roll-up phase, reproducing DeBonis (2013 NASA/TM—2013-217850)'s `64³` LES peak (`0.01135` vs. `0.0112`), and converging onto the `128³` spectral DNS trajectory (`RMSE(E_k) = 0.00174–0.00183`).

---

## 3. Phase 2 Marine Hydrofoil Tip-Vortex Wake & Tandem Aft-Stabilizer Calibration for `Chine` (`lam_les/tandem_wake_results.json`)

### 3A. `221,184`-Cell ($96 \times 48 \times 48, Re = 10^6, \alpha = 14^\circ$) 1-to-1 Throughput & Background $\nu_t$ Comparison vs. `urans.lam`

| Solver (`96×48×48 = 221,184` cells, `1,800` steps) | 1-Core C99 `-O3` | Apple M1 Metal GPU | GPU Throughput (`MLUPS`) | Logical Bandwidth (`vs. 68.25 GB/s` DRAM) | 25-Step C99/Metal Parity | Domain-Mean $\nu_t / \nu_0$ (Peak) |
|---|---:|---:|---:|---:|---:|---:|
| **`urans.lam` (`SA-URANS`, `20` f32/cell)** | `11.47 ms/step` | `0.6978 ms/step` (`1.26 s`) | `316.99 MLUPS` (`16.4×` C99) | `60.86 GB/s` (`89.2%`) | `4.47e-7` | `1,733.8×` (`7,993.3×`) |
| **`les.lam` (`Vreman-LES`, `23` f32/cell)** | `14.30 ms/step` | **`0.7885 ms/step` (`1.42 s`, `+13.0%`)** | **`280.51 MLUPS` (`18.1×` C99)** | **`68.44 GB/s` (`100.3%`, SLC-assisted)** | **`6.26e-7`** | **`65.6×` (`26.4× <` SA)** (`1,005.5×`) |
| **`les.lam` (`WALE-LES`, `23` f32/cell)** | `14.78 ms/step` | **`0.7894 ms/step` (`1.42 s`, `+13.1%`)** | **`280.18 MLUPS` (`18.7×` C99)** | **`68.36 GB/s` (`100.2%`, SLC-assisted)** | **`5.96e-7`** | **`34.7×` (`50.0× <` SA)** (`2,588.1×`) |

### 3B. `331,776`-Cell ($144 \times 48 \times 48, Re = 10^5, \alpha = 8^\circ$) Tip-Vortex Evolution ($x - x_{\text{TE}} \in [0.25\thinspace C, 4.0\thinspace C]$) vs. `Chine` Potential Wake

In `Chine`'s potential-flow trailing wake kernel (`wake_doublet_1img` in `Sources/ChineKernels/Images.swift`, ported in `lam_froude/froude.lam`), trailing vortex strips use a fixed asymptotic core radius **`rCore / C = 0.100`** (`smoothstep5` over $[0.8\thinspace C, 2.6\thinspace C]$) and remain straight at the unrolled geometric wingtips **`2 |y_c - y_mid| / b = 1.000`** with $\eta_q = q_{\text{stab}}/q_\infty \equiv 1.000$:

| Model (`144×48×48`, `2,400` steps) | Core Eddy Visc. $(\nu_t/\nu_0)_{\text{core}}$ at $3.0\thinspace C$ | Core Radius $r_c / C$ ($0.5\thinspace C \to 3.0\thinspace C$) | Vortex Span Fraction $2\lvert y_c - y_{\text{mid}}\rvert / b$ at $3.0\thinspace C$ | Stabilizer Span Downwash $\varepsilon_{\text{stab}}(3.0\thinspace C)$ | Dynamic-Pressure Ratio $\eta_q(3.0\thinspace C)$ |
|---|---:|---:|---:|---:|---:|
| **`SA-URANS` (`urans.lam`)** | `477.4×` *(floods vortex core)* | `0.114 → 0.341` (**`3.0×` core bloat**) | `0.840` | `6.22°` | `0.974` *(thick viscous wake)* |
| **`Vreman-LES` (`les.lam`)** | **`5.4×` (`88× <` SA)** | **`0.080 → 0.114`** | **`0.674`** *(inward roll-up)* | `11.69°` | `1.079` |
| **`WALE-LES` (`les.lam`)** | **`4.6×` (`104× <` SA)** | **`0.045 → 0.057` (`6.0×` tighter than SA)** | **`0.876`** *(near Betz $\pi/4 = 0.785$)* | **`4.27°`** | `1.086` |
| **`Chine` Potential Wake (`froude.lam`)** | `0` *(inviscid)* | `0.010 → 0.100` *(fixed `rCore`)* | `1.000` *(unrolled straight tips)* | `1.71°` | `1.000` |

### 3C. Paired Tandem Main Foil + Aft Stabilizer (`x_stab - x_TE = 3.0 C`, $b_{\text{stab}} = 0.65\thinspace b, \alpha_{\text{stab}} = +6^\circ$) & Calibration Conclusions for `Chine`

| Configuration (`144×48×48`, `2,400` steps, `2.81 s` GPU/run) | Main Foil $C_L$ | Aft Stabilizer $C_{L,\text{stab}}$ | Downwash Lift Change vs. Isolated | Aft Stabilizer $C_{D,\text{stab}}$ |
|---|---:|---:|---:|---:|
| **Isolated Aft Stabilizer (`WALE-LES`, no main foil)** | — | **`+0.1800`** | `0.0%` *(reference)* | `0.2033` |
| **Tandem `SA-URANS` (`urans.lam`)** | `0.2695` | `+0.0023` | `-98.7%` | `0.3157` (**`+55.3%` spurious wake-deficit drag**) |
| **Tandem `Vreman-LES` (`les.lam`)** | `0.0931` | `-0.0647` | `-136.0%` | `0.2158` (`+6.1%`) |
| **Tandem `WALE-LES` (`les.lam`)** | `0.0978` | **`+0.0207`** | **`-88.5%`** | **`0.2126` (`+4.6%`)** |

**Engineering Conclusions for `Chine`'s Potential-Flow Wake Model:**
1. **`Chine`'s `rCore = 0.10 C` Does *Not* Need Viscous Core Inflation**: The `r_c / C = 0.341` core bloat seen in `SA-URANS` at $3.0\thinspace C$ is a `~100×` eddy-viscosity artifact of transported 1-equation URANS inside rotational vortex cores. Under `Vreman-LES` (`r_c / C = 0.114`) and `WALE-LES` (`r_c / C = 0.057`), physical tip-vortex cores stay compact (`0.05–0.11 C`) all the way to $3.0\thinspace C$—meaning `Chine`'s existing `rCore = 0.10 C` far-wake regularization is already well-matched (or slightly conservative).
2. **Inward Betz Tip-Vortex Roll-Up (`b_eff / b ≈ 0.79–0.88`) Is the Dominant Missing Tandem Effect**: Leaving `Chine`'s trailing wake strips straight at $2\lvert y_c\rvert / b = 1.00$ underpredicts aft-stabilizer downwash (`1.71°` vs. `4.27°` in `WALE-LES`, where downwash cuts $+6^\circ$ stabilizer lift by `-88.5%`) because real trailing tip vortices contract inward toward Betz's $\pi/4 \approx 0.785$ span fraction, bringing both vortex cores closer to the aft stabilizer tips ($b_{\text{stab}} = 0.65\thinspace b$). Contracting trailing wake strip $y$-coordinates via $b_{\text{eff}}(x)/b = 1 - (1 - \tfrac{\pi}{4})(1 - e^{-(x - x_{\text{TE}})/(1.5 C)})$ captures this 3D downwash amplification analytically at zero panel-count cost.
