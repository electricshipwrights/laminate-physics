# Laminate `interFoam` — 3D Two-Phase 2-Pass Zalesak-MULES + 3D CICSAM + Balanced-Force `p_rgh` + Switchable SA-URANS / Vreman-LES

## 1. Laminate Static & `W_dyn` Dynamic Cost Ledger (`lam_interfoam/interfoam.lam`)

| Metric | Value |
|---|---|
| Source Size | **`176` non-blank SLOC** (`181` total lines, **`3,781` syntactic tokens** / `3,747` code tokens: `89`-SLOC / `2,501`-token 7-kernel SA-URANS core + `87`-SLOC modular Vreman-LES / 2nd-order Favre TVD-LW predictor) |
| Dictionary Words | **`168` words** (`50 [plumb]` sigil+digit + `118 [comp]` words; baseline 7-kernel SA core uses `82` words) |
| **Static Cost `L_static`** | **`1,245.60`** (`L_compute = 1,118.50` + `L_plumbing = 127.10`; expanded `4,663.65` = **`3.74×` dictionary static compression**; baseline SA core `789.30`) |
| **Dynamic Op Cost `W_dyn`** | **`2,125.98`** active 7-stage SA-URANS schedule (`@if2_mom_sa_predict = 408.19`, cut **`-39.7%`** from `3,526.77`) · **`2,906.48`** active 7-stage Vreman-LES schedule (`@if2_mom_les_predict = 1,188.69`; all-8-entrypoint `W_dyn_total = 3,314.67`) |
| Compiled Apple Metal Pipeline Size | `4,426` MSL lines (SA-Upwind schedule) · `5,207` MSL lines (Vreman-LES + 13-point TVD-LW schedule), **`0` per-thread stack spills** |
| Zero-Extra-Memory 2-Pass VOF & Algebraic SGS | Reuses `(p_prev, rhs)` in the 10-float `Cell` tuple for `(r_plus, r_minus)` during VOF sub-cycles and stores diagnostic `nu_sgs` in slot `nu_tilde` (**`40` bytes/cell unchanged**) |
| Multi-Backend Verification (`lam_interfoam/problems.json`) | **`9/9` milestones (`19/19` 3D test cases) PASS** `lam check -all -backend all` across VM, IEEE C99 (`-O3`), `c-emu`, and live Apple M1 Metal GPU (`closed-tank dMass = 0.00e+00`, including `if4_prgh_poisson_pcg` 4-level Exact-Galerkin MG-PCG across closed-tank, sponge, and open-atmosphere domains against 64-bit direct LU oracle) |

### Laminate `W_dyn`-Driven Algorithmic Optimizations & Air-Phase CFL Clamping
1. **Division-Free, `sqrt`-Free Closed-Form 3D CICSAM Law**: Inspecting `./lam stats -problems` (`W_dyn`) revealed `@if1a + @if1b` consumed `2,234.66` dynamic op units (`63%` of total solver cost) due to NVD divisions and 3D normal `sqrt` calls across 6 faces. Multiplying normalized CICSAM increments by `|phi_lam| = c` cancels `1 - td`, `da_tot`, and `1 / c` identically:
   $$a_{\text{CICSAM}} = \mathrm{sgn}(\phi_{\text{lam}})\thinspace s \cdot \mathrm{lerp}\negthinspace\Big(\min\big(c_{\text{hi}},\ \tfrac{1}{8} c(1-c)(u + 3d)\big),\ c_{\text{hi}},\ \gamma_f\Big), \quad c_{\text{hi}} = \min\big(c\thinspace d,\ (1-c)u\big)$$
   with $\gamma_f = \min\negthinspace\big(1,\ 1.5 \Delta\alpha_{LR}^2 / (\max(\Delta\alpha_{LR}^2, \overline{g^2}) + 10^{-8})\big)$ — **0 NVD divisions, 0 `sqrt` calls, exact to `8.3e-17`**.
2. **`shift3d` East-Face View Hoisting (`ew_zip`)**: Evaluating only the 3 East faces (`+x, +y, +z`) per cell and pulling West faces via zero-copy `shift3d(-delta)` views cut `@if1a` `W_dyn` from `1,110.83 → 423.94` (**`2.62×`**) and `@if1b` `W_dyn` from `1,123.83 → 409.94` (**`2.74×`**).
3. **`pEqn.H` Flux-Consistent Schedule**: Executing VOF sub-cycles immediately after `@if4_prgh_poisson` (using predicted `U*` + `p_rgh` before `@if5_vel_correct`) supplies discrete face-flux solenoidality (`max |div_h phi| = 8.88e-11` on single-step test fixtures).
4. **Air-Phase CFL Velocity Limiter (`±7.5 m/s` per axis in `@if5_vel_correct`)**: To maintain 3D explicit upwind momentum CFL stability ($\sum_d |u_d|\thinspace\Delta t / \Delta x < 1$) across `833:1` density-ratio entrapped air pockets under fixed Jacobi pressure sweeps, `@if5_vel_correct` clamps each corrected velocity component to `[-7.5, +7.5] m/s` (maximum 3D speed $7.5\sqrt{3} \approx 12.99\text{ m/s}$, giving $3 \times 7.5\thinspace\Delta t/\Delta x = 0.69 < 1$ at `dt = 0.625 ms, dx = 2.04 cm`).

---

## 2. Summary of Throughput, Logical Bandwidth & C99/Metal Parity Across All Four Runs

| 3D Two-Phase Case | Grid Cells (`Buffer`) | Dispatches / Step | M1 GPU Step Time | Physical Step Rate (`MCUPS`) | Sub-Kernel Rate (`MDUPS`) | Logical R+W Bandwidth (vs. `68.25 GB/s` M1 DRAM) | C99 vs. Metal Parity (`alpha` / all 10 fields) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Dam-Break + Obstacle** | `102,400` (`4.1 MB`) | `17` | `1.694 ms` | **`60.43 MCUPS`** (`30.7×` C99) | `1,027.39 MDUPS` (`1.03 GDUPS`) | `82.19 GB/s` (`120.4%`, SLC-assisted) | `4.17e-7` / `0.0094` (`20` steps) |
| **Hydrofoil Towing Tank** | `221,184` (`8.8 MB`) | `17` | `5.244 ms` | **`42.18 MCUPS`** (`19.0×` C99) | `717.08 MDUPS` | **`57.37 GB/s` (`84.1%`)** | `4.77e-6` / `0.0151` (`15` steps) |
| **MARIN 3D Dam-Break** | `573,440` (`22.9 MB`) | `27` | `37.09 ms` | **`15.46 MCUPS`** (`20.5×` C99) | `417.45 MDUPS` | **`33.40 GB/s` (`48.9%`)** | `5.96e-7` / `1.0 Pa` (`10` steps) |
| **Foil Breaking & Vent.** | `1,105,920` (`44.2 MB`) | `21` | `60.65 ms` | **`18.20 MCUPS`** (`13.7×` C99) | `382.12 MDUPS` | **`30.57 GB/s` (`44.8%`)** | `8.345e-7` / `1.0 Pa` (`5` steps) |

*(Note: At `102,400` cells, each `4.1 MB` ping-pong buffer fits partially in the Apple M1's System Level Cache across the 17 sub-kernel dispatches, so logical buffer traffic `82.19 GB/s` exceeds external DRAM wire bandwidth. On `0.22M–1.11M`-cell DRAM-resident grids, logical buffer throughput spans `44.8%–84.1%` of `68.25 GB/s`. The `1.0` all-fields max difference on MARIN and `1.11M` ventilation occurs in unnormalized dynamic pressure `p_rgh` measured in Pascals, where peak pressures reach `~9,200 Pa`.)*

---

## 3. High-Resolution Validation A — Official SPHERIC Test 2 / MARIN (Kleefsman et al., 2005) 3D Dam-Break (`160 × 56 × 64 = 573,440` Cells)

- **Setup**: Full `3.22 m × 1.00 m × 1.26 m` MARIN tank (`dx = 2.038 cm`, `5,734,400` state floats), initial reservoir `1.228 m × 0.550 m` initialized with the discrete $t = 0^+$ incompressible gate-release `p_rgh` field, 3D instrumented box at `x ∈ [2.3955, 2.5565 m], |y| ≤ 0.2015 m, z ≤ 0.161 m`, `27` GPU dispatches/step (`20` Heavy-Ball `p_rgh` sweeps + `2×` 2-pass 3D CICSAM-MULES), `2,000` steps (`t = 0..1.25 s` = **`54,000` GPU dispatches = `30.97 Billion` 3D sub-kernel cell dispatches**).
- **Throughput, Conservation & Air-Phase Velocity Clamp**:
  - Apple M1 Metal GPU: **`15.46 MCUPS` / `417.45 MDUPS`** (`37.09 ms/step`, `74.18 s` total GPU time, `33.40 GB/s` = `48.9%` M1 DRAM bandwidth, **`20.50×` faster** than 1-core C99 `-O3` at `760.21 ms/step`); 10-step (`270`-dispatch) C99 vs. Metal parity is **`5.960 × 10⁻⁷`** on VOF `alpha` and **`1.0 Pa`** across all 10 fields (`p_rgh`).
  - Strict boundedness **`alpha ∈ [0.000, 1.000]`** and total water volume drift **`dV/V0 = -2.26 × 10⁻⁴` (`0.023%`)** across `54,000` dispatches (`Z_max = 0.948 m`). During post-impact green-water splash (`t = 0.65..1.20 s`), `@if5_vel_correct`'s `±7.5 m/s` per-axis velocity limiter is active in entrapped light-air/spray cells (`u_max = 12.99 m/s`, relaxing to `9.39 m/s` at `t = 1.25 s`).
- **Quantitative Comparison Against Official 1,000 Hz SPHERIC Test 2 / MARIN Dataset (`marin_spheric_test2_exp.json`, extracted from `test_case_2_exp_data.xls`)**:
  - **Wave Probe `H4` (`x = 0.582 m` reservoir — `4.9 mm` RMSE)**: Smooth drawdown from `0.550 m` ($t=0$, lab `0.547 m`) → `0.465 m` (`t = 0.40 s`, lab `0.460 m`) → `0.335 m` (`t = 0.80 s`, lab `0.332 m`) → `0.278 m` (`t = 1.00 s`, lab `0.279 m`) → `0.230 m` (`t = 1.20 s`, lab `0.233 m`).
  - **Wave Probe `H2` (`x = 2.228 m` upstream of box — `12.2 mm` RMSE)**: Dry `0.000 m` until surge arrival at `t = 0.4125–0.425 s` (`0.063 m` at `0.425 s` vs. lab `0.060 m` at `0.425 s`, `0.046 m` onset at `0.400 s`), climbing to `0.153 m` at `t = 0.875 s` (lab `0.162 m`) and `0.198 m` at `t = 1.20 s` (lab `0.195 m`).
  - **Front-Face Impact Pressure Sensor `P1` (`x = 2.3955 m, y = -0.0255 m, z = 0.021 m`)**: Reaches a simulated slamming peak of **`9.209 kPa` at `t = 0.475 s`** (3D box force `F_x = 303.05 N`) vs. the official MARIN **`9.759 kPa` `25 ms`-window average peak** and **`11.239 kPa` raw `1,000 Hz` single-ms spike** at `t = 0.415 s` (~`60 ms` arrival delay on the uniform `2.04 cm` Cartesian mesh), then relaxes onto a **`5.17 → 4.14 → 3.36 kPa`** dynamic stagnation plateau (`t = 0.60, 0.80, 1.25 s`) compared to **`4.82 → 3.61 → 3.00 kPa`** in the MARIN `25 ms`-averaged trace (**`0.576 kPa` post-impact plateau RMSE** over `t = 0.50..1.25 s`, reflecting incomplete long-wavelength pressure relaxation under `20` fixed Heavy-Ball Jacobi sweeps without multigrid).

---

## 4. High-Resolution Validation B — `1,105,920`-Cell (`192 × 72 × 80`, `dx = 2.0 cm`) 3D Hydrofoil Wave-Breaking & Yawed T-Strut Ventilation Study

- **Setup**: `1,105,920` 3D cells (`11,059,200` state floats = `44.24 MB`/buffer), pitched NACA-4415 hydrofoil ($C = 0.56\text{ m} = 28\Delta x, \alpha = 12^\circ$) + $7^\circ$-leeway yawed surface-piercing NACA-0015 T-strut ($C_{\text{st}} = 0.40\text{ m} = 20\Delta x$) at $U_\infty = 1.85\text{ m/s}$, `21` dispatches/step, `480` steps (`10,080` dispatches = **`11.15 Billion` sub-kernel cell dispatches per case**).
- **Sustained Million-Cell M1 GPU Performance**: **`18.20 MCUPS` / `382.12 MDUPS`** (`60.65 ms/step`, `30.57 GB/s` = `44.8%` M1 DRAM bandwidth, **`13.66×` faster** than 1-core C99 `-O3` at `829.99 ms/step`); 5-step (`105`-dispatch) C99 vs. Metal parity is **`8.345 × 10⁻⁷`** on VOF `alpha` and **`1.0 Pa`** across all 10 fields.
- **Submergence & Interface-Sharpness Findings**: Reducing submergence from deep ($h/C = 0.75$) to shallow ($h/C = 0.28$) induces free-surface wave-breaking ($|\partial_x \eta|_{\max} = 0.927$, `42.8°`) and **reduces hydrofoil lift by `-45.8%`** (`763.08 N → 413.75 N`), while the yawed strut's subsurface ventilation pocket shrinks in absolute depth (`130.0 mm → 90.0 mm`, representing `57%` of the shallower submergence depth $h = 0.157\text{ m}$). Comparing Case 2 vs. Case 3 at identical shallow submergence ($h/C = 0.28$) isolates VOF sharpening: 3D CICSAM holds the breaking interface at **`0.66` cells** (`2.72×` sharper than unsharpened Van Leer TVD at `1.78` cells).

| 1.11M-Cell 3D Towing-Tank Case | Submergence $h/C$ ($Fr_h$) | Lift $F_z$ (N) | Drag $F_x$ (N) | Wave $[\eta_{\min}, \eta_{\max}]$ (mm) | Breaking Slope $\vert\partial_x \eta\vert_{\max}$ | Strut Ventilation Pocket | Interface Thickness (Diffuse Cells) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Deep + 3D CICSAM (`c_alpha=1.0`)** | `0.75` (`0.91`) | **`763.08 N`** | `313.11 N` | `[-147.0, +142.5]` | `0.710` (`35.4°`) | `130.0 mm` (`31%` of $h$) | **`0.85` cells** (`9,255`) |
| **2. Shallow Breaking + 3D CICSAM (`c_alpha=1.0`)** | `0.28` (`1.49`) | **`413.75 N` (`-45.8%` vs. Deep)** | `239.54 N` | `[-115.6, +173.8]` | **`0.927` (`42.8°`)** | **`90.0 mm`** (`57%` of $h$) | **`0.66` cells (`7,124`)** |
| **3. Shallow Breaking + Van Leer TVD (`c_alpha=0.0`)** | `0.28` (`1.49`) | `413.46 N` | `240.20 N` | `[-119.3, +170.0]` | `0.477` (`25.5°`, **`-48.5%`**) | `90.0 mm` (smeared) | `1.78` cells (`19,370`, **`2.72×` blur**) |

---

## 5. Switchable Two-Phase Large-Eddy Simulation (`@if2_mom_les_predict`) — Vreman (2004) Algebraic SGS + 2nd-Order Favre TVD-LW Validation

Replacing `@if2_mom_sa_predict` (`1`st-order donor upwind momentum + 1-equation Spalart–Allmaras URANS + arithmetic face viscosity) with `@if2_mom_les_predict` upgrades momentum and subgrid turbulence in `lam pipeline` schedules with zero changes to `@if1a`, `@if1b`, `@if3`, `@if4`, `@if5`, `@if6`, or the `40`-byte cell state layout:

1. **Interface-Damped Vreman (2004) Algebraic Subgrid-Scale (SGS) Eddy Viscosity (`W_dyn`-fused, `0` PDE transport steps)**:
   $$\nu_{\text{sgs}} = \min\negthinspace\left(\nu_{\text{cap}},\ f_{\text{fs}}\thinspace C_v \sqrt{\frac{B_\beta}{\alpha_{ij}\alpha_{ij} + 10^{-12}}}\right), \quad C_v = 2.5\thinspace C_S^2 = 0.07225, \quad f_{\text{fs}} = \frac{1}{1 + 4\thinspace\Delta x^2 \lvert\nabla_h \alpha\rvert^2}$$
   where $\alpha_{ij} = \partial u_j / \partial x_i$, $\beta_{ij} = \Delta x^2 \sum_m \alpha_{mi}\alpha_{mj}$, $B_\beta = \beta_{11}\beta_{22} - \beta_{12}^2 + \beta_{11}\beta_{33} - \beta_{13}^2 + \beta_{22}\beta_{33} - \beta_{23}^2$, and $\nu_{\text{cap}} = 0.12\thinspace\Delta x^2/\Delta t$. Unlike standard Smagorinsky or unstabilized 1-equation URANS models—which convert irrotational orbital gravity-wave strain $S_{ij}S_{ij} > 0$ and `833:1` interface velocity kinks into severe eddy-viscosity overproduction (Larsen & Fuhrman 2018; Devolder et al. 2017)—$B_\beta$ vanishes identically in pure planar shear and 1D/2D boundary-layer limits while $f_{\text{fs}}$ damps unresolved two-phase interface jumps across $\lvert\nabla_h \alpha\rvert \sim 1/\Delta x$.
2. **2nd-Order Favre Mass-Weighted, 3D-Courant-Stabilized Van Leer TVD-LW Convection (`zip_nbr12` `±2` Stencil)**:
   $$\mathbf{u}_f = \frac{\rho_L \mathbf{u}_L + \rho_R \mathbf{u}_R}{\rho_L + \rho_R}, \quad w_f = 1 - \min\negthinspace\Big(1,\ \big(\lvert u_{f,x}\rvert + \lvert u_{f,y}\rvert + \lvert u_{f,z}\rvert\big)\frac{\Delta t}{\Delta x}\Big), \quad q_f = q_U + \frac{1}{2}\thinspace w_f\thinspace \psi_{\text{VL}}(r)\thinspace(q_D - q_U)$$
   with $\psi_{\text{VL}}(r) = (r + \lvert r\rvert)/(1 + \lvert r\rvert)$. Von Neumann analysis of 3D unsplit forward-Euler advection shows that 1D per-axis Lax–Wendroff weights $1 - c_d$ are unstable along 3D diagonals ($\lvert G\rvert = 1.105$ at $c_x = c_y = c_z = 0.23$), whereas weighting by the **3D face Courant sum** guarantees $\lvert G(\boldsymbol{\theta})\rvert \le 1.000000$ across all 3D wavevectors and produces zero local-extremum violations across `833:1` density discontinuities. Favre mass-weighted face advection prevents `1.2 kg/m³` air spray from dragging `1,000 kg/m³` water without Rudman conservative density-division spikes; `SymVal` SROA loads only `(bc, u, v, w)` (`4` of `10` floats) from the outer `±2` stencil ring (`[ cell_ns_vel ] map -> 2 pull_nbr6_k`).
3. **Patankar Harmonic-Mean Face Dynamic Viscosity**:
   $$\mu_f = \frac{2\thinspace\mu_L\thinspace\mu_R}{\mu_L + \mu_R + 10^{-12}}, \quad \mu = \mu_{\text{mol}}(\alpha) + \rho(\alpha)\thinspace\nu_{\text{sgs}}$$
   Replaces arithmetic face averaging $\tfrac{1}{2}(\mu_L + \mu_R)$, preventing adjacent turbulent water cells ($\mu_w \gg \mu_a$) from imposing $\nu_{\text{eff,air}} \sim \mu_w/\rho_a \approx 833\thinspace\nu_w$ explicit diffusion blowup on light air cells at larger Courant steps.

### Head-to-Head Apple M1 Metal GPU Speed & Physics Validation (`scripts/run_interfoam_les_validation.py`, `lam_interfoam/les_validation_results.json`)

Because momentum prediction executes **`1` dispatch out of `19–27` dispatches per physical step**, increasing single-stage momentum compute from `W_dyn = 408.19` (`@if2_mom_sa_predict`) to `W_dyn = 1,188.69` (`@if2_mom_les_predict`, `2.91×`) adds only **`+9.1%` to `+15.4%` wall-clock GPU time per full two-phase step** on the Apple M1:

| 3D Validation Benchmark | SA-Upwind (`@if2_mom_sa_predict`) M1 GPU Speed | Vreman-LES (`@if2_mom_les_predict`) M1 GPU Speed (`Δt_wall`) | Key Physical Validation & Measured Trade-Offs (SA-Upwind → Vreman-LES) |
|---|---:|---:|---|
| **1. Progressive 2nd-Order Stokes Wave**<br>(`96×8×40 = 30,720` cells, `λ = 0.96 m`, `A₀ = 25 mm`, `2,400` steps = `3.05 T`, `23` disp/step) | `1.543 ms/step`<br>(`19.91 MCUPS`, `457.9 MDUPS`) | **`1.726 ms/step` (`+11.9%`)**<br>(`17.80 MCUPS`, `409.3 MDUPS`) | Spurious interface $\nu_t/\nu_w$ ($0.1 < \alpha < 0.9$) cut **`11.7×`** (`131.4×` mean / `151.6×` max → **`11.2×` mean / `29.5×` max**; bulk water `25.7× → 6.2×`); 3-period wave mechanical energy retention jumps **`68.0% → 83.5%`** (spurious energy loss nearly halved from `32.0%` to `16.5%`); diffuse cells `640 → 576` (`-10.0%`). |
| **2. 3D Dam-Break + Column Obstacle**<br>(`80×32×40 = 102,400` cells, `480` steps at `dt = 1.5 ms`, `19` disp/step, `2×` VOF) | `4.455 ms/step`<br>(`22.99 MCUPS`, `436.7 MDUPS`) | **`5.087 ms/step` (`+14.2%`)**<br>(`20.13 MCUPS`, `382.5 MDUPS`, `1.01e-6` 20-step `α` parity) | At high `dt = 1.5 ms`, SA-Upwind's arithmetic face viscosity triggers explicit air-diffusion blowup (`u_max = 12.99 m/s` pinned at the `±7.5 m/s` clamp, losing `19.0%` water volume out the open top), whereas Patankar harmonic-viscosity Vreman-LES stays physical (**`u_max = 4.22 m/s`**, never touching the clamp, open-top volume drift **`-0.24%` = `80×` better**). |
| **3. SPHERIC Test 2 / MARIN 3D Dam-Break**<br>(`160×56×64 = 573,440` cells, `2,000` steps = `54,000` dispatches, `27` disp/step) | `37.09 ms/step`<br>(`74.18 s`, `15.46 MCUPS`, `417.5 MDUPS`) | **`40.47 ms/step` (`+9.1%`)**<br>(`80.94 s`, `14.17 MCUPS`, `382.6 MDUPS`, `4.77e-7` 10-step `α` parity) | Box `P1` slamming impact arrives **`25.0 ms` (`40` steps) earlier** (`t = 0.4375 s` at `6.10 kPa` vs. `0.4625 s`, cutting arrival lag vs. MARIN's `0.40–0.415 s` impact by `~40%`); **`P1` peak reaches `9.742 kPa` vs. MARIN `9.759 kPa` `25 ms`-avg peak (`0.17%` diff**, vs. `9.209 kPa` / `-5.6%` in SA); `H2` onset at `0.4125 s` improves `0.026 → 0.046 m` (lab `0.053 m`); volume drift improves **`-2.26e-4 → -1.54e-4`**. Lower dissipation raises full-run `H4`/`H2` RMSE slightly (`4.9 → 5.3 mm`, `12.2 → 14.4 mm` from a faster far-wall return wave) and `P1` plateau RMSE (`0.58 → 0.83 kPa` under 20 fixed Jacobi sweeps). |
| **4. `1.11M`-Cell Shallow Breaking Foil & Strut**<br>(`192×72×80 = 1,105,920` cells, $h/C = 0.28$, `480` steps = `10,080` dispatches, `21` disp/step) | `60.78 ms/step`<br>(`29.17 s`, `18.20 MCUPS`, `382.1 MDUPS`) | **`70.16 ms/step` (`+15.4%`)**<br>(`33.68 s`, `15.76 MCUPS`, `331.0 MDUPS`) | Avoiding URANS eddy-viscosity damping inside the yawed T-strut suction vortex deepens the subsurface air-ventilation pocket **`+22.2%` (`90.0 → 110.0 mm`**, `1,886 cm³` pocket, `70%` of $h$), widens breaking wave elevation (`[-115.6, +173.8] → [-143.7, +181.7] mm`), sharpens interface thickness (`0.655 → 0.636` cells, `7,124 → 6,924` diffuse cells), increases hydrofoil lift (`413.8 → 476.9 N`, `+15.3%`), and cuts drag (`239.5 → 208.2 N`, `-13.1%`). |

---

## 6. Exact-Galerkin Geometric Multigrid-Preconditioned `Solver.pcg` Pressure Projection (`if4_prgh_poisson_pcg`, `V1 <= 1e-6` Residual Gate)

To close the `V1` elliptic Poisson residual gate (`<= 1e-6` in `validation/baselines.json`) on `833:1` air–water 3D domains without sacrificing the fast `37.09 ms/step` fixed-Jacobi option, `lam_interfoam/interfoam.lay` provides `if4_prgh_poisson_pcg` alongside `if4_prgh_poisson`, sharing the precision-polymorphic matrix-free **4-level Exact-Galerkin Geometric Multigrid V-Cycle preconditioner** (`cutMgBuildLevel0Periodic`, `cutMgCoarsen`, `cutMgVcycle4` in `stdlib/cutcell.lay`):

- **Exact Galerkin Coarse Hierarchy (`A_c = P^T A P`)**: Piecewise-constant active-cell prolongation `P` and exact `2×2×2` box-sum restriction `R = P^T` yield an exact 7-point coarse stencil at every level (`160×56×64 → 80×28×32 → 40×14×16 → 20×7×8`), preserving strict symmetry (`~1e-15`) and positive-definiteness across `833:1` air–water density jumps, immersed obstacles, and open-atmosphere Dirichlet pins. Symmetric Red–Black Gauss–Seidel pre/post-smoothing (`Red → Black` down, `Black → Red` up) cuts MARIN Krylov iterations **`~6.5×` vs. Red–Black GS (`128–158 → 20–25` iters/step)** and **`~15×` vs. diagonal Jacobi**, cutting M1 Metal step wall time **`5.17×` vs. RB-GS PCG (`1,362 → 264 ms/step` on initial 10 steps)**.
- **Full 2,000-Step MARIN 3D Dam-Break Comparison (`scripts/run_interfoam_marin.py --poisson pcg`, `lam_interfoam/marin_highres_pcg_results.json`)**:

| MARIN `160 × 56 × 64` (`573,440` cells, `2,000` steps) Metric | Fixed 20-Sweep Heavy-Ball Jacobi (`if4_prgh_poisson`) | 4-Level MG-Preconditioned `Solver.pcg` (`if4_prgh_poisson_pcg`) | V1 Gate / Comparison |
|---|---:|---:|---|
| Discrete Poisson Residual `||Ap - b|| / ||b||` | `1.63 × 10⁻⁴` | **`7.82 × 10⁻⁷`** (`tol = 5e-7`) | **PASS (`V1 <= 1e-6`, `208×` tighter)** |
| `P1` Post-Impact Plateau RMSE (`t ≥ 0.50 s`) | `0.576 kPa` | **`0.565 kPa`** | **Improves below Jacobi baseline** |
| `P1` Slamming Peak (`25 ms`-avg lab `9.76 kPa`) | `9.21 kPa` (`-5.6%`) | **`9.20 kPa`** (`-5.7%`) | **PASS (`V1 <= 10%`)** |
| Wave Probes `H4` / `H2` RMSE | `4.9 mm` / `12.2 mm` | **`4.9 mm` / `12.2 mm`** | **PASS (`V1 <= 4.9 / 12.2 mm`)** |
| Water Volume Conservation `|dV / V0|` | `2.26 × 10⁻⁴` (`0.023%`) | **`2.51 × 10⁻⁴` (`0.025%`)** | **PASS (`V1 <= 0.1%`)** |
| 10-Step C99 vs. Metal `alpha` Parity | `5.96 × 10⁻⁷` | **`2.98 × 10⁻⁷`** | **`2.0×` tighter parity** |
| M1 Metal Step Time (vs. 1-core C99 `-O3`) | **`37.09 ms/step`** (`20.5×` C99) | `346.96 ms/step` (`3.56×` C99 at `1,234 ms/step`; `242 ms/step` early) | **`9.35×` step-time trade-off** for `V1 <= 1e-6` exact projection |

- **Honest Engineering Trade-Off**: Fixed 20-sweep Heavy-Ball Jacobi runs asynchronously on the GPU in a single command buffer (`37.09 ms/step`, `15.46 MCUPS`), whereas `Solver.pcg` performs host-synchronized Krylov dot products across unified memory twice per iteration (`20–25` iters/step with 4-level MG → `346.96 ms/step` full-run mean across splashing steps, `~9.4×` slower than fixed Jacobi, though `>5×` faster than RB-GS PCG). Both kernels coexist in `interfoam.lay` and are selectable via `--poisson {jacobi,pcg}` in `scripts/run_interfoam_marin.py`.
