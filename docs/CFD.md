# 3D Hydrodynamics & CFD Experiments in Laminate — A Plain-English Guide to Speed & Physics Quality

> **Interactive Visualizations:** Open [`docs/index.html`](index.html) to explore live Apple M1 GPU outputs—including an **interactive 3D orbitable WebGL MARIN dam-break player**, 2D Kelvin ship wakes, wave-cancelled hull optimization, 3D turbulent hydrofoil stall slices, `128³` (`2.10M`-cell) swirling-sphere interface recovery, `573k`-cell MARIN dam-break sensor traces, and `1.11M`-cell breaking waves & strut air-ventilation pockets.
> **Language & Compiler Guide:** For Laminate's 35 primitives, routing sigils, `SymVal` symbolic compiler, `lam grad` reverse-mode AD, `float32` kernel buffer ABI, non-trapping Metal GPU semantics, and `W_dyn` agent pipeline, see **[`electricshipwrights/laminate`](https://github.com/electricshipwrights/laminate)**.

---

## 1. What Are We Actually Simulating? (A Layman's Guide to Marine CFD)

"Computational Fluid Dynamics" (CFD) isn't one single algorithm. When engineers design a modern **hydrofoil-assisted boat**—a slender hull skimming the water surface, lifted by an underwater airplane-like wing (*hydrofoil*) attached via a vertical strut slicing through the waterline—they climb a **five-rung ladder of physical difficulty**. Each rung adds a major real-world physical effect that normally requires a different class of simulation software.

*(Note on code size: `.lam` files in this repository are written in dense, comment-free point-free concatenative notation with file-local numbered `[plumb]` wiring helpers such as `~1` and long single-line definitions up to `1,682–5,288` characters; we therefore report both non-blank line counts and syntactic token counts below.)*

### Rung 1 — Floating & Tipping Balance (`hydrostatics.lam`, 46 SLOC / 876 tokens)
- **Physical question:** Before the boat starts moving, how deep does it sink into the water, and how much does its bow tip up or down when wind heels it sideways?
- **How it works in plain English:** Pure 3D geometry + Archimedes' principle. We slice the curved 3D hull into cross-sections, clip them against a tilted waterplane, and run a nested root-finder that balances upward buoyancy against downward weight and pitching torque across thousands of heel angles simultaneously.

### Rung 2 — Wave-Making Drag & "Noise-Cancelling" Hulls (`kochin.lam`, 51 SLOC / 1,029 tokens + `kochin_ad.lam`, 155 SLOC / 2,986 tokens, 0 manual AD lines)
- **Physical question:** Even if water had *zero* friction, why does a moving boat still feel strong drag—and how should we reshape the hull and underwater wing to cancel it?
- **How it works in plain English:** A moving hull continuously pushes water aside, radiating energy away in Lord Kelvin's famous **$19.47^\circ$ V-shaped wake** of surface gravity waves (*Kochin / Havelock wave theory*). By placing a lifting wing underwater beneath the hull, the wing's wave trough can destructively interfere with the hull's wave crest—**like noise-cancelling headphones for ocean waves**.
- **Why reverse-mode AD matters (algorithmic + GPU speedup):** A 3D curved-panel boat mesh has **3,072 corner coordinates** (`x, y, z`). Evaluating 3 coordinates at a time via forward-mode `Dual3` AD (as in the external `Chine` Swift codebase, not bundled in this repo) requires **`1,024` forward passes** (`7.71–15.28 seconds` on 8 CPU cores). Laminate's auto-generated reverse-mode adjoint (`./lam grad`) propagates wave-drag sensitivity *backwards* to **all 3,072 coordinates in a single reverse pass**—taking `105.3 ms` on 1 CPU core in C99 (`73×–145×` algorithmic + CPU speedup) and **`10.1 ms` on the M1 GPU** (`10.4×` GPU speedup over 1-core C99; `763×–1,512×` combined speedup over `1,024`-pass CPU forward AD), letting L-BFGS reshape the hull to cut wave drag by **28.4%** at constant displaced volume.

### Rung 3 — Underwater Turbulence, Boundary Layers & Wing Stall (`urans.lam`, 63 SLOC / 1,448 tokens)
- **Physical question:** Real water *does* have friction. When the underwater wing pitches up steeply ($14^\circ$) at high speed (Reynolds number $Re = 1{,}000{,}000$), does the flow stay attached or tear away into a turbulent stall?
- **How it works in plain English:** At $Re = 10^6$, smooth flow shatters into microscopic swirling eddies far too small to resolve directly without a supercomputer. Industrial aerodynamics and marine CFD solve **URANS** (*Unsteady Reynolds-Averaged Navier–Stokes*):
  - **Bulk 3D fluid motion (`D3Q19` Lattice–Boltzmann):** Instead of solving differential equations directly, each 3D grid cell tracks packets of fluid streaming to its **18 nearest neighbors** (plus rest) and colliding every step.
  - **Turbulent mixing (`Spalart–Allmaras`):** Alongside the fluid, a coupled 3D transport equation tracks "eddy viscosity"—the aerospace industry's standard one-equation model for how sub-grid turbulence thickens boundary layers, triggers suction-side stall, and rolls up twin tornado-like wingtip vortices.

### Rung 4 — Violently Sloshing Air & Water Together (`vof3d.lam`, 36 SLOC / 1,122 tokens + `interfoam.lam`, 176 SLOC / 3,781 tokens: 89-SLOC SA core + 87-SLOC switchable Vreman-LES)
- **Physical question:** What happens right at the violent air–water boundary when a wall of water slams into deck cargo (*dam break*), when operating a hydrofoil at shallow submergence ($h/C: 0.75 \to 0.28$) throws up a steep **$42.8^\circ$ breaking wave** and **drops lift by 45.8%**, or when atmospheric air gets sucked down a yawed surface-piercing strut (*ventilation*, forming a `90–130 mm` subsurface air pocket)?
- **Why this is the "final boss" of marine CFD (modeled on OpenFOAM's `interFoam`):**
  1. **The 833-to-1 Weight Cliff:** Water (`1,000 kg/m³`) is **833 times heavier** than air (`1.2 kg/m³`) across a paper-thin surface. Naive pressure solvers generate fake hurricane-speed air currents over calm water; `interfoam.lam` uses *balanced-force hydrostatic-shifted pressure* (`p_rgh`) so calm water produces exact zero spurious motion.
  2. **Water Cannot Be Squeezed (Global Pressure Coupling):** Because water is incompressible, pushing fluid in one cell instantaneously pushes fluid across the whole tank. Every single time step runs **12 to 20 coupled 3D Pressure-Poisson sweeps** across the entire grid so velocity remains divergence-free.
  3. **Keeping Water From Blurring Into Fog (Volume-of-Fluid / VOF):** Each 3D cell stores its water fraction $\alpha \in [0, 1]$ (`1` = pure water, `0` = pure air). Standard fluid schemes smear that sharp jump across **6 to 16 grid cells** within seconds—turning splashing water into grey fog! Laminate implements **2-Pass Zalesak-MULES** flux limiting coupled with **3D CICSAM** interface sharpening, holding the water–air surface inside **0.64–0.66 of a single grid cell** while conserving water volume to parts per million.
  4. **Switchable Two-Phase Large-Eddy Simulation (`@if2_mom_les_predict`):** Standard URANS models overproduce artificial eddy viscosity across wavy free surfaces (`131×` molecular water viscosity) and inside concentrated vortex cores. Swapping `@if2_mom_sa_predict` for `@if2_mom_les_predict` activates **interface-damped Vreman (2004) algebraic SGS LES** + **2nd-order Favre mass-weighted, 3D-Courant-stabilized Van Leer TVD-LW momentum convection** + **Patankar harmonic face viscosity**—cutting spurious free-surface $\nu_t$ **`11.7×`**, boosting 3-period Stokes wave energy retention from `68.0%` to **`83.5%`**, deepening yawed-strut air ventilation **`+22.2%`** (`90 → 110 mm`), and matching the MARIN `P1` 25 ms-averaged slamming peak to **`0.17%`** (`9.74` vs. `9.76 kPa`, arriving `25 ms` earlier) for only **`+9.1%–15.4%`** GPU step overhead.

### Rung 5 — 6-DOF Vessels Rolling, Pitching & Drifting in Oblique Ocean Waves With Analytic `SE(3)` SDF Cut-Cells (`seakeeping.lam`, 556 SLOC / 6,529 tokens)
- **Physical question:** When a ship encounters oncoming head waves ($\beta = 180^\circ$), bow-quartering oblique seas ($\beta = 135^\circ$), or resonant beam waves ($\beta = 90^\circ$), how strongly does it surge, sway, heave, roll, pitch, and yaw (*6-DOF Response Amplitude Operators*, RAOs), how rapidly does free roll decay via wave radiation and bilge vortex shedding, what longitudinal and lateral 2nd-order wave drift forces act on the hull, and how does morphing from a round-bilge Wigley hull to an equal-displacement flared hard-chine V-hull suppress resonant roll and added wave drag?
- **Why 6-DOF curved hulls break Cartesian voxel grids (and how Analytic `SE(3)` SDF Cut-Cells fix it):**
  1. **Eliminating Voxel Staircase "Layer Popping" & `-22%` Metacentric Roll Error:** Representing a curved, rolling and pitching ship hull as binary `0/1` Lego-brick voxels on a `5.0 cm` Cartesian grid causes whole layers of cells to pop abruptly from water to solid—creating **`5.3×` jagged heave-stiffness spikes** (`[5,886, 31,147] N/m`), losing **`22.0%` of transverse roll metacentric stiffness $C_{44}$** (`108.15` vs. exact `138.70 N·m/rad` at $5^\circ$ heel), and generating spurious pitch/roll hydrostatic side-forces. `seakeeping.lam` hoists a unit-quaternion rotation matrix $R^T(\mathbf{q}) \in SO(3)$ (`0` per-cell trig ops!) and evaluates an **analytic Sampson-gradient-normalized 3D hull Signed Distance Function** $\phi(R^T(\mathbf{x} - \mathbf{x}_{\text{cg}}))$ directly in `.lam` every step (`W_dyn = 132.5`), mapping $\phi$ through a $C^1$ cubic smoothstep ($\epsilon = 0.85\Delta x$) to continuous cell solid fractions $\chi \in [0, 1]$ and face open apertures $a_f \in [0, 1]$—recovering $C_{44}$ to **`-4.8%`** (`131.98 N·m/rad`), cutting spurious pitch/roll forces **`3.3×–8.0×`**, and keeping sub-cell heave stiffness smooth (`[8,951, 12,675] N/m`).
  2. **6-DOF Moving-Hull Piston Fluxes, Quaternion Newton–Euler FSI & 4-Wall Directional Stokes Basin:** Every VOF, momentum, and Pressure-Poisson face flux scales by $a_f$, moving hull faces inject 3D rigid-body piston flux $(1 - a_f)(\mathbf{v}_{\text{cg}} + \boldsymbol{\omega} \times \mathbf{r})$, interior-only Brinkman penalization ($\chi > 0.5$) enforces 6-DOF kinematics without freezing outer boundary layers, `@sk6_forces_moments` reduces the full 6-component wrench $(\mathbf{F}, \mathbf{M})$ into zero-copy Metal unified memory for quaternion Newton–Euler integration, and a 4-wall directional `waves2Foam` relaxation frame injects oblique/beam 2nd-order Stokes waves ($\psi = k_x x + k_y y - \omega_e t$) while absorbing radiated waves in all directions.

---

## 2. How to Read the Speed & Quality Numbers

All benchmarks below were measured on **one fanless 2020 base Apple M1 laptop** (8-core integrated GPU, `68.25 GB/s` unified DRAM bandwidth—not a server GPU cluster). *(External `Chine` Swift + GCD + Apple MLX numbers were measured on the same M1 machine against the external `Chine` codebase, which is not bundled in this repository.)*

### Decoding Speed
- **Plain Wall-Clock Time:**
  - Full 3D hydrofoil-craft wave resistance + 4,096-point 2D Kelvin wake: **`1.80 milliseconds`** (`555` full 3D hull evaluations/sec; **`8.4×–10.6×` faster** than `Chine`'s 769-SLOC / 6,332-token Swift + GCD + Apple MLX GPU engine).
  - Exact wave-drag gradient across all **3,072** 3D mesh coordinates: **`10.10 milliseconds`** on Metal GPU (`105.3 ms` on 1-core C99; **`10.4×` GPU hardware speedup**, and **`763×–1,512×` faster** than `Chine`'s `1,024`-pass 8-core Swift forward-mode `Dual3` run at `7.71–15.28 seconds`).
  - `221,184`-cell (`4.42M` variables) 3D turbulent hydrofoil flow (`1,800` steps): **`1.24 seconds`** (`0.69 ms`/step).
  - `102,400`-cell 3D dam-break tank (`480` physical steps = `8,160` full 3D GPU kernel dispatches simulating `0.72 s` of physical splashing): **`0.81 seconds`** (`1.69 ms`/step).
  - **`1,105,920`-cell** (`11.1M` floats, `2.0 cm` mesh) 3D breaking-wave & strut-ventilation towing tank (`10,080` 3D GPU dispatches): **`~29 seconds`**.
- **Effective Logical Buffer Bandwidth Across Grid Scales (`44.8%–84.1%` on DRAM-Resident Grids):**
  - Counting strict logical buffer traffic (`bytes_read + bytes_written` per kernel dispatch divided by GPU time) relative to the base M1's `68.25 GB/s` unified DRAM bandwidth shows how cache residency and stencil halo gathers affect throughput across problem sizes:

| Solver & 3D Run | Grid Cells (Buffer Size) | Logical R+W Bandwidth | Share of `68.25 GB/s` M1 DRAM | Memory Regime |
|---|---:|---:|---:|---|
| `interfoam.lam` Dam-Break | `102,400` (`4.1 MB`/buf) | `82.19 GB/s` | `120.4%` | Partially System-Level-Cache resident across 17 ping-pong dispatches |
| `interfoam.lam` Towing Tank | `221,184` (`8.8 MB`/buf) | `57.37 GB/s` | **`84.1%`** | DRAM-resident streaming |
| `urans.lam` D3Q19 + SA | `221,184` (`17.7 MB`/buf) | `54.05 GB/s` | **`79.2%`** | DRAM-resident 19-neighbor LBM streaming |
| `interfoam.lam` MARIN Tank | `573,440` (`22.9 MB`/buf) | `33.40 GB/s` | **`48.9%`** | Larger 3D stride halo misses (`56 × 64` cross-section) |
| `interfoam.lam` Foil Breaking | `1,105,920` (`44.2 MB`/buf) | `30.57 GB/s` | **`44.8%`** | Full DRAM streaming (`88.5 MB` ping-pong working set) |

- **`MCUPS` (Physical Time-Steps/s) vs. `MDUPS` / `GDUPS` (Kernel Dispatches/s):**
  - `1 MDUPS` (or `MLUPS` for single-kernel LBM) = **1 million sub-kernel cell dispatches per second**, whereas `1 MCUPS` = **1 million complete physical multi-stage cell time-steps per second**.
  - On the `102,400`-cell dam-break, each physical time step executes **17 sub-kernel dispatches** (momentum + Poisson RHS + `12` `p_rgh` sweeps + `2×2`-pass VOF + velocity projection), so **`1.03 GDUPS` (`1,027.39 MDUPS`)** corresponds to **`60.43 MCUPS`** (`60.43 million` complete 17-stage cell time-steps/sec, **`30.7×` faster** than single-core `-O3` C99 at `1.97 MCUPS`).

### Decoding Physics Quality (Validation & Numerical Trade-Offs)
1. **Laboratory Wave-Tank Gauge Validation:**
   - **Martin & Moyce (1952):** Coarse `102k`-cell dam-break surge-front kinematics $X_{\text{front}}/a(T^*)$ closely track the classical experimental surge data.
   - **Official 1,000 Hz SPHERIC Test 2 / MARIN Dataset (`Kleefsman et al., 2005`, `test_case_2_exp_data.xls`, `573,440` cells, `2,000` steps = `0..1.25 s`):**
     - *Reservoir wave probe `H4` (`x = 0.582 m`):* Matches the MARIN gauge across the entire drawdown to **`4.9 mm` RMSE** (`0.465 vs. 0.460 m` at `0.40 s`; `0.335 vs. 0.332 m` at `0.80 s`; `0.278 vs. 0.279 m` at `1.00 s`; `0.230 vs. 0.233 m` at `1.20 s`).
     - *Upstream wave probe `H2` (`x = 2.228 m`):* Matches the MARIN gauge to **`12.2 mm` RMSE** (`0.063 vs. 0.060 m` at `0.425 s`; `0.153 vs. 0.162 m` at `0.875 s`; `0.198 vs. 0.195 m` at `1.20 s`).
     - *Box front-face pressure sensor `P1` (`x = 2.3955 m, y = -0.0255 m, z = 0.021 m`):* Reaches **`9.21 kPa` at `t = 0.475 s`** under 1st-order upwind + SA-URANS (`37.09 ms/step`) and **`9.74 kPa` (`0.17%` diff) with `25 ms` earlier impact arrival** under 2nd-order Favre TVD-LW + Vreman-LES (`40.47 ms/step`, `+9.1%`), compared to the official MARIN **`9.76 kPa` `25 ms`-window average peak** and **`11.24 kPa` unfiltered `1,000 Hz` single-ms spike** at `t = 0.415 s`, before relaxing onto a **`5.17 → 3.36 kPa`** dynamic stagnation plateau vs. **`4.82 → 3.00 kPa`** measured (`0.58–0.83 kPa` plateau RMSE under 20 fixed Jacobi sweeps).
     - *Air-phase CFL velocity clamp (`±7.5 m/s` per axis):* During post-impact green-water splash (`t = 0.65..1.20 s`), `@if5_vel_correct` actively clamps entrapped light-air/spray cells to `±7.5 m/s` per component ($u_{\max} = 7.5\sqrt{3} = 12.99\text{ m/s}$, relaxing to `9.39 m/s` at `1.25 s`) to keep the `1.2 kg/m³` air phase within the 3D explicit upwind CFL bound ($3 \times 7.5 = 22.5\text{ m/s} < \Delta x/\Delta t = 32.6\text{ m/s}$).
2. **Sub-Cell Water–Air Sharpness (`0.64–0.66` Grid Cells):**
   - On the `2,097,152`-cell ($128^3$) **3D LeVeque (1996) swirling-sphere torture test**, naive Donor Upwind smears the surface across **`16.30` cells (`85.00%` shape error)** and 2nd-order Van Leer TVD smears it across **`5.88` cells (`26.07%` error)**. Laminate's 3D CICSAM-MULES solver (`vof3d.lam`) recovers the sphere at **`0.64`-cell thickness** and **`4.32%` shape error (`19.7×` more accurate than Upwind)**, and resolves **`42.8°` steep breaking hydrofoil waves** at **`0.66`-cell** sharpness (`2.72×` sharper than unsharpened TVD).
3. **Strict Conservation Laws:**
   - Two-phase water volume conserved to **`0.0002%–0.023%`** across up to **`54,000` GPU dispatches (`30.97 billion` cell dispatches)** (`dV/V0 = -2.26e-4` on MARIN); single-step test fixtures verify discrete flux divergence to **`8.88e-11`**; hull optimization preserves displaced volume to **`6.7e-16 m³`**.
4. **64-Bit Oracles, All-Fields CPU/GPU Parity & Non-Trapping Metal GPU Semantics:**
   - *Wave drag (`R_W`):* `kochin.lam` Metal GPU spectrum gives **`40.192662 N`** vs. external `Chine` `f64` **`40.192648 N`** (**`3.49e-7`** rel. diff); `kochin_ad.lam` `@ad1` Metal GPU gives **`40.192645 N`** vs. standalone Python `f64` **`40.192671 N`** (**`6.38e-7`** rel. diff).
   - *AD gradients:* **9 stratified 3D vertex coordinates** cross-checked against 64-bit central finite differences agree to **`2.55e-7`**, while C99 vs. Metal GPU parity across **all `3,072` vertex partials** is **`9.54e-7 N/m`**.
   - *Multi-step 3D C99 vs. Metal GPU parity:* **`4.17e-7`** across all `4.42M` floats in 25-step `urans.lam`. In two-phase `interfoam.lam`, VOF water-fraction `alpha` agrees to **`4.17e-7`–`4.77e-6`** (`102k`/`221k`, 255–340 dispatches) and **`5.96e-7`–`8.34e-7`** (`573k` MARIN / `1.11M` ventilation, 105–270 dispatches), while the maximum difference across **all 10 fields** (dominated by unnormalized pressure `p_rgh` in Pascals, where peak pressures reach `~9,200 Pa`) is **`0.0094`–`0.0151`** on `102k`/`221k` and **`1.0 Pa`** on `573k`/`1.11M`.
   - *Backend runtime error differences (`TargetMetal` vs. VM/C99):* While well-defined numerical trajectories match to `10^-7..10^-5` (and `./lam check -backend all` executes VM, C99, and live Metal shaders side by side), GPU compute shaders cannot abort mid-kernel—so on invalid inputs where the VM and C99 trap, `TargetMetal` clamps out-of-bounds `at` indices to `[0, len-1]`, returns `0` for integer `/ 0` and `% 0` (and IEEE `±Inf`/`NaN` for float `/ 0.0`), and clamps `sqrt(x)` to `0` for all `x < 0`.

---

## 3. Master Speed & Physics-Quality Scorecard (Apple M1)

| Experiment & Physical Regime | Laminate Source | Problem Scale | Apple M1 Speed & Bandwidth | Verified Physics Quality & Trade-Offs |
|---|---:|---|---|---|
| **1. 2-DOF Free-Trim Boat Hydrostatics**<br>([`hydrostatics.lam`](../lam_hydro/hydrostatics.lam) · [`RESULTS.md`](../lam_hydro/RESULTS.md)) | **46 SLOC**<br>(`876` tokens) | `4,096` heel/displacement solves × nested root-finder | **`1.25 ms` batch (`3.28M` 2-DOF solves/s GPU; `65×` 1-core C99)** | **`1.15e-6` max error** vs. analytical wall-sided barge & 64-bit polygon oracle |
| **2. 3D Curved-Panel Wave Drag & Kelvin Wake**<br>([`kochin.lam`](../lam_kochin/kochin.lam) · [`RESULTS.md`](../lam_kochin/RESULTS.md)) | **51 SLOC**<br>(`1,029` tokens) | `256` curved 3D panels (`2,304` GL nodes) + `32` wakes × `1,024` modes × `4,096` wake pts | **`1.80 ms` GPU (`8.4×–10.6×` vs. external `Chine` Swift+MLX; `25.2×` wake at `6.89B` phasors/s; `11.7×` 1-core C99 `k1`)** | **`3.49e-7` $R_W$ rel. diff** (`40.192662 N` vs. `Chine` `f64` `40.192648 N`); `4.89e-9 m` RMS wake parity; $19.47^\circ$ Kelvin cusp |
| **3. Reverse-Mode 3D Hull Shape Optimization**<br>([`kochin_ad.lam`](../lam_ad/kochin_ad.lam) · [`RESULTS.md`](../lam_ad/RESULTS.md)) | **0 manual AD**<br>(`155` SLOC / `2,986` tok) | All **`3,072`** 3D quad vertex partials × `1,024` wave modes | **`10.10 ms` GPU (`10.4×` 1-core C99 at `105.3 ms`; `763×–1,512×` vs. `1,024`-pass CPU forward `Dual3`)** | **`2.55e-7` vs. `f64` FD** (9 sampled DOFs) & `9.54e-7` C/GPU parity (all `3,072`); cuts $R_W$ **`-28.35%`** at constant volume |
| **4. 3D `D3Q19` LBM + Spalart–Allmaras URANS**<br>([`urans.lam`](../lam_urans/urans.lam) · [`RESULTS.md`](../lam_urans/RESULTS.md)) | **63 SLOC**<br>(`1,448` tokens) | `221,184` cells (`4.42M` DOFs/step), $\alpha=14^\circ$ NACA-4415 foil + T-strut, $Re=10^6$ | **`0.69 ms`/step (`1,800` steps in `1.24 s` = `321.71 MLUPS`; `54.05 GB/s` = `79.2%` M1 DRAM BW; `16.6×` C99)** | **`4.17e-7` 25-step C99/Metal parity** (all `4.42M` floats); mass drift `< 0.030%`; suction stall & twin wingtip vortices |
| **5. 3D 5-Scheme VOF Interface Engine**<br>([`vof3d.lam`](../lam_vof/vof3d.lam) · [`RESULTS.md`](../lam_vof/RESULTS.md)) | **36 SLOC**<br>(`1,122` tokens) | 3D LeVeque swirling sphere: $64^3 \to 96^3 \to 128^3 =$ **`2,097,152` cells** (`8.05B` dispatches) | **`235.1 MDUPS` (`117.6 MCUPS` / sub-step) at $128^3$ (`34.6×` 1-core C99)**; `0` bytes per-thread stack spill | **`4.32%` rel. $L_1$ error** (**`19.7× <` Upwind**'s `85.0%`); **`0.64`-cell** interface thickness; `dV/V0 = -1.9e-6`; `3.17e-5` $\alpha$ parity |
| **6. 3D Two-Phase 833:1 `interFoam` CFD (SA / Vreman-LES)**<br>([`interfoam.lam`](../lam_interfoam/interfoam.lam) · [`RESULTS.md`](../lam_interfoam/RESULTS.md)) | **176 SLOC**<br>(`89` SA + `87` LES, `3,781` tok) | `31k` Stokes · `102k` dam-break · `221k` towing · **`573k` MARIN** · **`1.11M`-cell** breaking/vent. | **`60.4 MCUPS`** (`1.03 GDUPS`, `0.81 s`) at `102k`; **`30.6–57.4 GB/s` (`45%–84%` DRAM BW)** at `0.22–1.11M` (`+9.1%–15.4%` for LES) | Matches **Martin & Moyce** + **SPHERIC/MARIN** (`H4` `4.9–5.3 mm`, `H2` `12.2–14.4 mm` RMSE, **`P1` `9.74` LES / `9.21` SA vs. `9.76 kPa`** 25 ms-avg); **`11.7×` <** wave $\nu_t$; **`0.64–0.66`-cell** `42.8°` wave |
| **7. 3D 6-DOF Vessel-in-Waves VOF Seakeeping & `SE(3)` Cut-Cells**<br>([`seakeeping.lam`](../lam_seakeeping/seakeeping.lam) · [`RESULTS.md`](../lam_seakeeping/RESULTS.md)) | **556 SLOC**<br>(`6,529` tokens) | `102k` head-wave tank + `164k` 6-DOF basin × `26` disp/step × `15` runs (`343,174` GPU dispatches) | **`9.81 ms`/step (`102k`) & `15.10 ms`/step (`164k`)** (`159.2 s` total = **`277–282 MDUPS`**; **`12.5×` 1-core C99**; `0.0040 Pa` 6-DOF parity) | **Wigley IV** free roll decay $T_n = 1.476\text{ s}$ (`-1.8%` vs. $GM_T$), chine doubles damping (`ζ = 0.0818`, `1.91×`) & cuts beam-sea Roll RAO **`-61.6%`** + head-wave $\Delta R_{AW}$ **`-44.3%`**; oblique $\beta = 135^\circ$ excites all 6 DOFs |

---

## 4. 3D MARIN Dam-Break Animation & Context vs. Published OpenFOAM (`interFoam`) Benchmarks

![3D MARIN Dam-Break Animation (interfoam.lam, 89 SLOC / 2,501 tokens on Apple M1 GPU)](dambreak_3d.gif)

*Above: 51-frame volumetric 3D Surface-Nets ($\alpha = 0.50$) free-surface reconstruction of `lam_interfoam/interfoam.lam` (`89` SLOC / `2,501` tokens) simulating the **MARIN / Kleefsman et al. (2005)** `3.22 m × 1.00 m × 1.00 m` 3D dam-break tank (`112 × 40 × 46 = 206,080` 3D cells, `1,600` physical steps = `40,000` Metal GPU kernel dispatches covering `t = 0.00 .. 1.44 s` in **`19.34 s` pure Apple M1 GPU time**), showing gravity collapse past wave probes `H4` (cyan) and `H2` (green), 3D slamming impact on the golden instrumented box (`P1`), 3D horseshoe splash crown & dry wake cavity, far-wall runup, and overturning return wave. Open [`docs/index.html#dambreak-3d`](index.html#dambreak-3d) to orbit, zoom, and scrub this 3D mesh interactively in WebGL.*

### Measured Apple M1 Throughput & Published External OpenFOAM (`interFoam`) Reference Points

To compare across different mesh sizes and step counts, the table below reports measured wall-clock runtime, **MCUPS** (*Million Cell-Updates Per Second*, where 1 cell-update = **one complete physical two-phase time step** of a 3D cell, including all internal VOF sub-cycles and Pressure-Poisson iterations—distinct from raw sub-kernel dispatches `MDUPS`), logical R+W bandwidth, and measured speedup over Laminate's single-core `clang -O3` C99 baseline on the same Apple M1, alongside two published external datacenter benchmarks on the same Kleefsman / SPHERIC Test 2 MARIN dam-break geometry:

| Solver & Hardware Platform | Mesh & Case (`833:1` Water–Air Dam-Break / Free-Surface) | Wall-Clock Time | Physical Step Throughput (`MCUPS`) | Logical Bandwidth & Measured Context |
|---|---|---:|---:|---|
| **Laminate (`interfoam.lam`)** · **Apple M1 Laptop GPU** (`68.25 GB/s`, ~15 W) | `102,400` cells · 3D Dam-Break + Obstacle (`480` steps = `0.72 s`, 17 disp/step) | **`0.81 s`** (`1.69 ms`/step) | **`60.43 MCUPS`** (`1,027 MDUPS`) | `82.2 GB/s` (SLC-assisted) · **`30.7×` M1 1-core C99** |
| **Laminate (`interfoam.lam`)** · **Apple M1 Laptop GPU** | `221,184` cells · 3D Free-Surface Hydrofoil + Strut (`320` steps, 17 disp/step) | **`1.68 s`** (`5.24 ms`/step) | **`42.18 MCUPS`** (`717 MDUPS`) | **`57.4 GB/s` (`84.1%` DRAM)** · **`19.0×` M1 1-core C99** |
| **Laminate (`interfoam.lam`)** · **Apple M1 Laptop GPU** | `206,080` cells · 3D MARIN Animation (`1,600` steps = `1.44 s`, 25 disp/step) | **`19.34 s`** (`12.09 ms`/step) | **`17.05 MCUPS`** (`426 MDUPS`) | `34.1 GB/s` (`50.0%` DRAM) · `51` 3D Surface-Nets frames |
| **Laminate (`interfoam.lam`)** · **Apple M1 Laptop GPU** | `573,440` cells · 3D MARIN SPHERIC Test 2 (`2,000` steps = `1.25 s`, 27 disp/step) | **`74.18 s`** (`37.09 ms`/step) | **`15.46 MCUPS`** (`417.5 MDUPS`) | **`33.4 GB/s` (`48.9%` DRAM)** · **`20.5×` M1 1-core C99** |
| **Laminate (`interfoam.lam`)** · **Apple M1 Laptop GPU** | `1,105,920` cells · 3D Hydrofoil Wave-Breaking & Ventilation (`480` steps, 21 disp/step) | **`29.11 s`** (`60.65 ms`/step) | **`18.20 MCUPS`** (`382.1 MDUPS`) | **`30.6 GB/s` (`44.8%` DRAM)** · **`13.7×` M1 1-core C99** |
| **Laminate (`interfoam.lam`)** · **1 CPU Core** (`clang -O3` C99 on Apple M1) | `102k–1.11M` cells · Identical 2-pass MULES + 3D CICSAM + Poisson | `52.1–830 ms`/step | **`0.75–2.22 MCUPS`** / core | `1.0×` measured M1 single-core C99 baseline |
| **OpenFOAM v2412 `interFoam`** · **26-Core Intel Xeon Platinum 8480+** (~350 W server)\* | `4,894,216` cells · Published SPHERIC Test 2 MARIN Dam-Break (`6.0 s` flow) | **`5 h 37 m` (`20,220 s`)** | — *(step count not published)* | Unstructured `fvMesh` (`f64`, `GAMG`/`PCG` + MULES) |
| **GPU Unstructured `interFoam` (`brae`)** · **1 × NVIDIA H100 PCIe 80 GB** (`2,000 GB/s` HBM)\* | `4,894,216` cells · Same SPHERIC Test 2 MARIN Dam-Break (`6.0 s` flow) | **`28 min` (`1,680 s`)** | — *(step count not published)* | **`11.9×` faster wall time** than 26-core Xeon Platinum 8480+ |

*\*Published external reference ([`brae.sh`](https://brae.sh) OpenFOAM v2412 `interFoam` validation benchmark): SPHERIC Test 2 / Kleefsman et al. (2005) `4,894,216`-cell unstructured 3D MARIN dam-break (`6.0 s` physical duration), comparing OpenFOAM v2412 on `26` Intel Xeon Platinum 8480+ cores (`5 h 37 m`) against `brae` GPU-resident unstructured `interFoam` on `1 ×` NVIDIA H100 PCIe 80 GB + 1 CPU core (`28 min`). OpenFOAM was not benchmarked locally on the Apple M1.*

### Architectural Differences: Structured `interfoam.lam` vs. Unstructured OpenFOAM `interFoam`

1. **Zero Sparse-Matrix Indirection (`shift3d` Constant Offsets vs. `lduMatrix` Owner/Neighbour Pointers):** OpenFOAM treats every grid—even a rectangular wave tank—as an arbitrary unstructured polyhedral graph (`owner[]` and `neighbour[]` face-lookup tables + `lduMatrix` sparse CSR/LDU off-diagonal arrays). Laminate's `shift3d(dx, dy, dz)` compiles to compile-time constant stride arithmetic (`in[idx + stride]`) with zero index tables, letting a `68.25 GB/s` fanless M1 laptop sustain **`44.8%–84.1%` of DRAM bandwidth** on `0.22M–1.11M`-cell grids (and `82.2 GB/s` cache-assisted on `102k` cells).
2. **`SymVal` Register Fusion vs. Heap-Allocated Operator Fields:** In OpenFOAM C++, operator-overloaded expressions like `fvc::div(phi, U) - fvc::laplacian(nuEff, U)` allocate, populate, and re-read whole-mesh `tmp<volVectorField>` heap buffers for each sub-operator. Laminate unboxes the entire 10-variable cell tuple into GPU registers—reading `40 B` and writing `40 B` per cell (`0` temporary buffers, `0` stack spills).
3. **Compact `f32` Cell State & `W_dyn`-Reduced Zero-Division 3D CICSAM:** Storing `10 × f32` (`40 B/cell`) halves memory traffic relative to `f64` fields + `f64` sparse matrix coefficients while preserving `0.0002%–0.023%` volume conservation, and `./lam stats` `W_dyn` optimization eliminated all NVD divisions and `sqrt` calls from 3D CICSAM.

### Honest Engineering Trade-Offs: What OpenFOAM `interFoam` Gives You That `interfoam.lam` (`89`-SLOC SA / `176`-SLOC SA+LES) Trades Away

Speed on structured grids is not a free lunch—OpenFOAM pays its `lduMatrix` indirection tax to buy three capabilities that a compact `89–176`-SLOC single-grid Cartesian solver deliberately omits:

- **Body-Fitted Unstructured Polyhedral / Prism Boundary-Layer Meshes & Dynamic AMR:** OpenFOAM's `snappyHexMesh` and `dynamicRefineFvMesh` wrap complex curved ship hulls with wall-normal prism layers ($y^+ \approx 1$) and adaptively split octree cells right along the water–air surface. `interfoam.lam` uses a uniform Cartesian grid with immersed-solid masking (`mask = 0`), which is well suited for wave tanks, green-water slamming, and submerged appendages at $\Delta x = 2\text{–}3\text{ cm}$ but stair-steps thin curved boundary layers unless refined globally.
- **Algebraic Multigrid (`GAMG` / `PCG`) vs. Fixed Heavy-Ball Jacobi Sweeps & Air-Phase CFL Clamping:** OpenFOAM solves the variable-density elliptic Poisson equation globally to `1e-8..1e-10` tolerances using hierarchical `GAMG` coarse-grid agglomeration ($O(N)$ scaling to 50M+ cells and large implicit Courant numbers). Laminate runs a fixed `12–20` matrix-free Heavy-Ball damped-Jacobi sweeps per step (`0.08–1.1 ms`/sweep on M1 GPU) paired with a `±7.5 m/s` per-axis velocity clamp in `@if5_vel_correct` (`12.99 m/s` 3D speed ceiling, keeping 3D explicit upwind Courant numbers `< 1` in entrapped `1.2 kg/m³` air pockets). On the `573k`-cell MARIN run, this matches `H4` (`4.9 mm` RMSE) and `H2` (`12.2 mm` RMSE) closely, with a ~`60 ms` arrival delay at `P1` (`0.475 s` vs. `0.415 s`) and a ~`0.35–0.55 kPa` higher late-time pressure plateau (`0.58 kPa` RMSE); scaling to 10M+ cells or large Courant numbers would require adding geometric multigrid (`restrict3d` / `prolong3d`).
- **Implicit Turbulence, Moving 6-DOF Meshes & Industrial BC Ecosystem:** OpenFOAM includes hundreds of boundary conditions, implicit viscous solvers, cavitation/phase-change models, and 6-DOF rigid-body mesh motion (`sixDoFRigidBodyMotion`) accumulated over 20+ years.

---

## 5. Reproducing or Inspecting Individual Solvers

Every `.lam` solver has a deterministic verification suite (`problems.json`), pre-emitted Apple Metal compute shader (`generated_*.metal`), and detailed engineering writeup (`RESULTS.md`):

```bash
# Run dual-backend (VM + IEEE C99 -O3 + static Metal shape) verification on all corpora
# (or pass `-backend all` on macOS with a Metal GPU to also execute and cross-check live Metal shaders):
./lam check -corpus lam_hydro/hydrostatics.lam  -problems lam_hydro/problems.json        -all -backend both
./lam check -corpus lam_kochin/kochin.lam       -problems lam_kochin/problems.json       -all -backend both
./lam check -corpus lam_ad/kochin_ad.lam        -problems lam_ad/problems.json           -all -backend both
./lam check -corpus lam_urans/urans.lam         -problems lam_urans/problems.json        -all -backend both
./lam check -corpus lam_vof/vof3d.lam           -problems lam_vof/problems.json          -all -backend both
./lam check -corpus lam_interfoam/interfoam.lam   -problems lam_interfoam/problems.json      -all -backend both
./lam check -corpus lam_seakeeping/seakeeping.lam -problems lam_seakeeping/problems.json     -all -backend both

# Inspect static sigil/compute cost + dynamic hardware ops/cell (W_dyn):
./lam stats -corpus lam_interfoam/interfoam.lam -problems lam_interfoam/problems.json
```
