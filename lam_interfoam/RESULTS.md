# Laminate `interFoam` — 3D Two-Phase 2-Pass Zalesak-MULES + 3D CICSAM + Balanced-Force `p_rgh` + SA-URANS

## 1. Laminate Static & `W_dyn` Dynamic Cost Ledger (`lam_interfoam/interfoam.lam`)

| Metric | Value |
|---|---|
| Source Size | **`89` non-blank SLOC** (`92` total lines, **`2,501` syntactic tokens** / `2,467` AST lexemes; longest line `1,682` chars) |
| Dictionary Words | **82 words** (`35 [plumb]` sigil+digit + `47 [comp]` words) |
| **Static Cost `L_static`** | **`789.30`** (`L_compute = 701.50` + `L_plumbing = 87.80`; expanded `3,184.65` = **`4.03×` dictionary static compression**) |
| **Dynamic Op Cost `W_dyn_total`** | **`2,125.98`** (cut **`-39.7%`** from `3,526.77` via 0-div/0-`sqrt` algebraic CICSAM + `shift3d` East-face hoisting) |
| Expanded Primitive AST Size | `2,467` AST lexemes → **`17,343` expanded primitive lexemes** (**`7.03×` AST expansion**) |
| Zero-Extra-Memory 2-Pass VOF Architecture | Reuses `(p_prev, rhs)` in the 10-float `Cell` tuple to store `(r_plus, r_minus)` during VOF sub-cycles (**`40` bytes/cell unchanged**) |
| Multi-Backend Verification (`lam_interfoam/problems.json`) | **7/7 milestones (`14/14` 3D test cases) PASS** `./lam check -all -backend both` (`closed-tank dMass = 0.00e+00`) |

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
