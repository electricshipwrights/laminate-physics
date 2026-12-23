# Laminate `seakeeping` — 3D 6-DOF Two-Phase Vessel-in-Waves VOF + Analytic `SE(3)` Hull SDF Cut-Cell Apertures + Quaternion Brinkman FSI

> **Provenance & freshness note:** Sections 2–6 (`seakeeping_results.json`) were regenerated on **`2026-12-22` on Laminate v2** (Apple M4 Max, `γ = 1.0` unfiltered acceleration, adaptive period-by-period settling gate $\le 2\%$ over 3 consecutive periods, wide `128 × 64 × 20` 4-wall absorbing basin for all regular-wave runs; replacing the archived `2026-12-13` v1 4.5 s transient runs, Issue #76). Sections 7–8 (`irregular_results.json`, `irregular_basin_results.json`) were run on **`2026-12-20`** on Laminate v2, and Section 9 describes the current v2 differentiable FSI kernel (`sk_evolve_two_level_fsi_f64`).

## 1. Current Laminate v2 Source & Archived v1 Cost Ledger (`lam_seakeeping/seakeeping.{lam,lay}`)

| Metric | Value |
|---|---|
| Current Laminate v2 Source Size | **`938` non-blank, non-comment SLOC** (`1,140` total lines: `seakeeping.lam` `479` SLOC + `seakeeping.lay` `459` SLOC, importing `stdlib.{core,vec,vof,turbulence,waves,stencil3d,cutcell,sdf_brick}`) |
| Archived v1 Cost Ledger (`2026-12-13`) | `556` v1 SLOC (`6,529` tokens, `L_static = 2,530.95`, `W_dyn_total = 2,907.44` across the 8 regular-wave kernels; `26`-dispatch schedule-weighted `W_dyn`/step = `6,754.39`); current v2 `lam stats` spans all 13 kernels (`seakeeping.lay` adds `SDFBrick`, two-level brick, and `@grad` FSI evolution) |
| Cell & Config Layout (Regular/Irregular VOF Pipeline) | `13`-float `Cell` (`52 B/cell`, caching `(x, y, z)` and smooth solid fraction `chi`) + `31`-float `Cfg` (`Sim6`, `Wave6`, `Hull19`: 6 geometry scalars + 7 `SE(3)` pose scalars `(x_cg, y_cg, z_cg, qw, qx, qy, qz)` + 6 rigid-body velocities `(vx, vy, vz, wx, wy, wz)`) + optional `SkSea` irregular-sea tail |
| Multi-Backend Verification (`lam_seakeeping/problems.json`) | **`16/16` entrypoints PASS** `lam check -all -backend all` (VM + IEEE C99 `-O3` + `c-emu` `df64` + live Apple Silicon Metal GPU) |

### Analytic `SE(3)` 3D Hull SDF + Smooth Cut-Cell Apertures + Quaternion 6-DOF Brinkman FSI Architecture
1. **Zero-Lookup Analytic `SE(3)` Quaternion Wigley / Hard-Chine Hull SDF (`@sk0_sdf_hull`, `W_dyn = 132.53`)**: Hoists the unit quaternion $\mathbf{q} = (q_w, q_x, q_y, q_z) \in S^3 \mapsto R^T(\mathbf{q}) \in SO(3)$ (`3×3` transpose rotation matrix) and hull geometry reciprocals (`2/L, -4/L, 1/T, 2/T, 1/(2ε)`) outside `map` (`O(1)` per grid, `0` per-cell trig calls!), transforming each cell center into body coordinates $\mathbf{x}_b = R^T(\mathbf{q})(\mathbf{x} - \mathbf{x}_{\text{cg}})$ in `9` FMAs and evaluating the Sampson-gradient-normalized signed distance $\phi(\mathbf{x}_b)$ for a continuous parametric family morphing between parabolic Wigley cross-sections (`chine = 0.0`) and flared V-chine hulls (`chine = 1.0`). A $C^1$ cubic smoothstep ($\epsilon = 0.85\thinspace\Delta x$) maps $\phi$ to cell solid fraction $\chi \in [0, 1]$ and face open apertures $a_f = \mathrm{clamp}(1 - \tfrac{1}{2}(\chi_L + \chi_R), 0, 1)$.
2. **6-DOF Moving-Boundary Piston Projection & Interior-Only Brinkman Penalization (`@sk2`–`@sk5`)**:
   - Every cell inside or adjacent to the hull evaluates the exact 3D rigid-body velocity field $\mathbf{u}_{\text{body}}(\mathbf{x}) = \mathbf{v}_{\text{cg}} + \boldsymbol{\omega} \times (\mathbf{x} - \mathbf{x}_{\text{cg}})$.
   - Face fluxes in `@sk1a/@sk1b` (2-pass Zalesak-MULES + 3D CICSAM), `@sk2` (division-hoisted Patankar harmonic-viscosity two-phase momentum + Egorov-damped SA turbulence, `W_dyn = 461.34`), `@sk3` (exact 3-axis face-invariant 6-DOF moving-hull piston divergence $\nabla \cdot (a_f \mathbf{u}^* + (1 - a_f)\mathbf{u}_{\text{body}})$, `W_dyn = 346.04`), `@sk4` (`18` Heavy-Ball `833:1` variable-density `p_rgh` sweeps, `W_dyn = 152.07`), and `@sk5` (balanced-force cut-cell projection, `W_dyn = 268.34`) weight every flux by $a_f$.
   - Implicit 3-vector Brinkman velocity enforcement ($b_{\text{wt}} = 25 \max(0, 2\chi - 1)^2$) turns on strictly inside the hull skin ($\chi > 0.5 \iff \phi < 0$), leaving outer fluid cut-cells ($\chi \le 0.5$) free of artificial drag halos.
3. **Directional Oblique `waves2Foam` 2nd-Order Stokes Wave-Maker & 4-Wall Absorbing Basin**: Supports arbitrary 2D horizontal wavevectors $\mathbf{k} = (k_x, k_y) = k(\cos(180^\circ-\beta), \sin(180^\circ-\beta))$ ($\psi = k_x x + k_y y - \omega_e t$, Doppler-shifted $\omega_e = \omega_0 + k_x U_0$, orbital velocity $(U_0 + u_{\text{orb}} k_x/k,\; u_{\text{orb}} k_y/k,\; w_{\text{orb}})$). On the narrow `160 × 32 × 20` head-wave towing tank, longitudinal relaxation (`bc ∈ (0, 1]` inlet, `bc ∈ [-1, 0)` outlet) drives head waves; on the wide `128 × 64 × 20` 6-DOF basin (`6.4 m × 3.2 m × 1.0 m`), a 4-wall perimeter frame acts either as an omnidirectional calm absorbing beach (`bc ∈ [-1, 0)`, for free roll decay) or a 4-wall directional incident-Stokes relaxation basin (`bc ∈ (0, 1]`, simultaneously injecting oblique/beam waves and absorbing radiated/diffracted waves on all 4 walls).
4. **8-Scalar 6-Wrench Gauss–Green Reducer & Quaternion Newton–Euler Host Integrator (`@sk6_forces_moments`, `W_dyn = 142.68`)**: Reconstructs wet-fluid $(\alpha, p_{\text{rgh}}, u, v, w)$ across a 7-point pore-weighted stencil using `1` reciprocal division per cell, integrates pressure + 3D viscous traction $d\mathbf{F}$ and torque $d\mathbf{M} = (\mathbf{x} - \mathbf{x}_{\text{cg}}) \times d\mathbf{F}$ over $d\mathbf{S} = \int \nabla\chi\thinspace dV$, and reduces **`8` scalars** `((water_vol, mix_ke), ((Fx, Fy, Fz), (Mx, My, Mz)))`. Coupled in zero-copy Apple Metal unified memory (`MTLResourceStorageModeShared`) to a principal-axis Euler rotational equation $I_b \dot{\boldsymbol{\omega}}_b + \boldsymbol{\omega}_b \times (I_b \boldsymbol{\omega}_b) = R^T \mathbf{M}_w$ with exact exponential-map unit-quaternion updates $\mathbf{q} \leftarrow \mathbf{q} \otimes \exp(\tfrac{1}{2}\overline{\boldsymbol{\omega}}_b \Delta t)$, `dof_mask` bitmask locking (`20` = 2-DOF heave+pitch, `28` = free roll decay, `63` = full 6-DOF), and soft horizontal towing-carriage mooring springs ($\omega_{\text{moor}} = 1.15\text{ rad/s} \ll \omega_e$).

---

## 2. Analytic `SE(3)` SDF Smooth Cut-Cell vs. Binary Voxel 6-DOF Hydrostatics (`102,400`-Cell 3D Grid)

Evaluated directly via compiled `@sk6_forces_moments` on the `160 × 32 × 20` ($\Delta x = 5.0\text{ cm}$) 3D mesh for **Journée (1992) Wigley Hull IV** ($L = 3.00\text{ m}, B = 0.60\text{ m} = 12\Delta x, T = 0.1875\text{ m} = 3.75\Delta x$, CG at design waterline $z_{\text{cg},0} = 0 \implies GM_T = +0.0943\text{ m}$, exact $\rho_w g \nabla_0 = 1,471.50\text{ N}$, exact $C_{33} = 11,772.0\text{ N/m}$, exact $C_{44} = 138.70\text{ N}\cdot\text{m/rad}$):

| 6-DOF Hydrostatic Quality Metric (`dx = 5.0 cm`) | Exact Analytical | Smooth `SE(3)` SDF Cut-Cell ($\epsilon = 0.85\Delta x$) | Binary Voxel Staircase (`@if6`-style) | Improvement |
|---|---:|---:|---:|---|
| Calm Buoyancy $F_z(0)$ | `1,471.50 N` | `1,501.47 N` (`+2.04%`) | `1,494.07 N` (`+1.53%`) | Comparable static volume |
| **Roll Metacentric Stiffness $C_{44}$ at $\phi = 5.0^\circ$ Heel** | **`138.70 N·m/rad`** | **`131.98 N·m/rad` (`-4.8%`)** | `108.15 N·m/rad` (`-22.0%`) | **`4.5×` more accurate transverse $GM_T$ stiffness** |
| **Spurious Lateral Force $F_y$ at $\phi = 5.0^\circ$ Roll** | `0.0000 N` | **`+0.0889 N`** | `+0.2960 N` | **`3.3×` lower spurious roll side-force** |
| Spurious Longitudinal Force $F_x$ at $\theta = 3.0^\circ$ Pitch | `0.0000 N` | **`-0.0640 N`** | `-0.5104 N` | **`8.0×` lower spurious pitch drag** |
| Sub-Cell Heave Stiffness $C_{33}(\delta z)$ Range ($\delta z \in \pm 0.5\Delta x$) | `11,772 N/m` | **`[8,951, 12,675] N/m`** (`1.42×` span) | `[5,886, 31,147] N/m` (`5.29×` span) | **Eliminates `5.3×` voxel layer-popping spikes** |

---

## 3. Apple Metal GPU Throughput & 10-Step Full 6-DOF Oblique-Wave C99/Metal Parity

- **Campaign Scale (`128 × 64 × 20 = 163,840`-Cell 4-Wall Absorbing Basin, `2,129,920` State Floats, `22` Pipeline Stages/Step, Apple M4 Max)**:
  - **2-DOF Head-Wave & Flared-Chine Sweep (`8` runs: `2` calm tares + `6` adaptively settled wave runs)**: `12,267` steps in **`13.84 s`** GPU (`1.13 ms/step`).
  - **6-DOF Roll Decay & Directional Oblique/Beam-Wave Sweep (`6` runs: `2` roll decays + `4` adaptively settled 6-DOF runs)**: `20,695` steps in **`23.20 s`** GPU (`1.12 ms/step`).
  - **14-Run Settled Campaign Total**: **`32,962` physical 3D steps = `725,164` Metal GPU pipeline stages** completed in **`37.04 seconds`** pure Apple M4 Max GPU time (**`145.8 MCUPS` / `3,207.2 MDUPS`**, **`387×` faster** than 1-core `-O3` C99 at `644.5 ms/step`).
- **10-Step (`220`-Stage) Full Unlocked 6-DOF (`dof_mask = 63`) Oblique-Wave ($\beta = 135^\circ$) C99 vs. Metal Parity (`163,840` cells = `2,129,920` state floats, `γ = 1.0`)**:
  - Kinematic & VOF fields (`alpha, nu_t, chi, u, v, w`): **`max_abs = 1.639 × 10⁻⁵`**, `mean_abs = 8.735 × 10⁻⁹`.
  - Dynamic pressure `p_rgh`: **`max_abs = 2.121 × 10⁻³ Pa`**.
  - Coupled 6-DOF trajectory `(x_cg, y_cg, z_cg, roll, pitch, yaw)`: **`max |Δpos| = 0.0000 mm`**, **`max |Δatt| = 0.0000°`**.

---

## 4. 6-DOF Calm-Water Free Roll Decay (`128 × 64 × 20` Basin, 4-Wall Absorbing Beach, `γ = 1.0`)

Released from an initial heel angle $\phi_0 = +10.0^\circ$ in still water ($A_0 = 0, U_0 = 0$, `dof_mask = 28`: free heave + roll + pitch, `700` steps = `3.50 s`, 4-wall calm absorbing beach eliminating side-wall reflections, unfiltered acceleration $\gamma = 1.0$) at constant displacement $\nabla_0 = 0.150\text{ m}^3$ ($M = 150.0\text{ kg}$):

| Hull Form (`M = 150.0 kg`) | Beam $B$ (m) | Analytical $GM_T$ (m) | Analytical $T_{n,\phi}$ Est. (s) | VOF Measured $T_{n,\phi}$ (s) | Log-Decrement Damping $\zeta_\phi$ | Roll Extrema Sequence Across `3.50 s` (deg) |
|---|---:|---:|---:|---:|---:|---|
| **Round-Bilge Wigley IV (`chine = 0.00`)** | `0.6000` | `+0.0943` | `1.503 s` | **`1.436 s` (`-4.5%`)** | **`0.0492`** (`4.92%`) | `+10.00° → -8.34° → +7.06° → -6.15° → +5.38°` |
| **Flared Hard-Chine V-Hull (`chine = 0.75`)** | `0.7385` | `+0.2419` | `1.155 s` | **`1.165 s` (`+0.9%`)** | **`0.0872`** (**`1.77×` Wigley**) | `+10.00° → -7.23° → +5.17° → -4.02° → +3.17° → -2.52°` |

> **Integrator bias & instrumentation (`REVIEW.md` P1-8):** Runs now default to $\gamma = 1.0$ (disabling the artificial acceleration low-pass filter, so $\Delta\zeta_{\text{filter}} = 0$) and record `acc_filter_gamma`, `acc_filter_damping_bias`, and `position_limit_hits` (`0` across all runs). Only the explicit trapezoidal half-step lag remains ($\Delta\zeta_{\text{total}} \approx -\tfrac{1}{4}\omega_n \Delta t \approx -0.0054$ for Wigley / $-0.0067$ for chine in a first-order pure-restoring-force estimate, giving lag-adjusted estimates `0.0546` vs. `0.0939`).

- **Physical Insight**: The round-bilge Wigley hull matches its analytical metacentric roll period to **`4.5%`** (`1.436 s` vs. `1.503 s`) and exhibits light roll damping (`ζ_φ = 4.92%`). Morphing `.lam`'s hull SDF to the equal-displacement flared hard-chine V-hull (`chine = 0.75`) raises transverse metacentric height `2.57×` (`0.0943 → 0.2419 m`, shortening $T_{n,\phi}$ to `1.165 s`, `+0.9%` vs. analytical estimate) while **raising total roll damping by `1.77×` (`ζ_φ = 8.72%`)** via bilge-chine vortex shedding and stronger beam-wave radiation—decaying initial $10^\circ$ roll down to `2.52°` in `3.50 s` vs. `5.38°` for Wigley IV.

---

## 5. Full Unlocked 6-DOF Directional Wave Heading Sweep ($\beta = 180^\circ, 135^\circ, 90^\circ$ on `128 × 64 × 20` Basin, Motions Settled)

All 6 DOFs unlocked (`dof_mask = 63`, $\gamma = 1.0$, soft horizontal carriage mooring $\omega_{\text{moor}} = 1.15\text{ rad/s} \ll \omega_e$, 4-wall directional `waves2Foam` Stokes relaxation basin, $\lambda / L = 1.25$ [$\lambda = 3.75\text{ m}, k = 1.6755\text{ rad/m}$], nominal $A_0 = 3.5\text{ cm}$), run until every excited harmonic motion DOF settles within `2%` over 3 consecutive wave periods (`11T–21T`, `13.1–38.2 s`), compared against the **in-repo closed-form analytical strip-theory approximation** (`stf_6dof_oblique_rao` in `scripts/run_seakeeping_waves.py` — **not** an external validated strip-theory solver or experimental dataset):

| Hull, Heading $\beta$ & Settled Duration | Surge RAO (VOF / STF) | Sway RAO (VOF / STF) | Heave RAO (VOF / STF) | Roll RAO (VOF / STF) | Pitch RAO (VOF / STF) | Yaw RAO (VOF / STF) | Mean Wave Drift $(\Delta\overline{F}_x,\; \Delta\overline{F}_y)$ *(unsettled, not gated)* |
|---|---|---|---|---|---|---|---|
| **Wigley IV · $\beta = 180^\circ$ Head** ($\text{Fr} = 0.20$, `13.11 s / 11T`) | **`0.211`** / `0.247` | **`0.000`** / `0.000` | **`0.700`** / `0.801` | **`0.000`** / `0.000` | **`1.046`** / `0.958` | **`0.000`** / `0.000` | **`(+2.79 N, +0.00 N)`** |
| **Wigley IV · $\beta = 135^\circ$ Quartering** ($\text{Fr} = 0.20$, `25.18 s / 19T`) | **`0.313`** / `0.315` | **`0.316`** / `0.394` | **`0.841`** / `0.877` | **`2.908`** / `1.732` | **`0.740`** / `0.830` | **`0.393`** / `0.295` | **`(+1.68 N, +2.22 N)`** |
| **Wigley IV · $\beta = 90^\circ$ Beam** ($\text{Fr} = 0.00$, `38.19 s / 21T`) | **`0.004`** / `0.000` | **`1.601`** / `1.328` | **`1.049`** / `0.988` | **`2.452`** / `4.714` | **`0.004`** / `0.000` | **`0.002`** / `0.000` | **`(+0.01 N, +4.47 N)`** |
| **Flared V-Chine · $\beta = 90^\circ$ Beam** ($\text{Fr} = 0.00$, `20.00 s / 11T`) | **`0.004`** / `0.000` | **`1.524`** / `1.309` | **`1.045`** / `0.952` | **`1.586`** / `2.114` (**`-35.3%`**) | **`0.004`** / `0.000` | **`0.002`** / `0.000` | **`(+0.01 N, +7.78 N)`** |

> **Mean-force caveat:** The settling gate checks harmonic motion RAOs only (`mean_forces_settled: false`). The calm-water drag tare is a fixed `3.5 s` run (whose mean drag continues to creep `14.2 → 13.7 → 15.2 N` over `20 s`), and mean wave drift shifts substantially if runs continue past motion settling (e.g. `+2.79 → +4.59 N` on 6-DOF head, `+1.68 → +2.41 N` on quartering). Treat mean drift values above as indicative/unsettled.

- **Settling & Beat-Envelope Correction (Issue #76)**: In the old fixed `4.6 s` runs, oblique ($\beta = 135^\circ$) and beam ($\beta = 90^\circ$) Wigley roll stopped right on the first transient beat crest between $\omega_e$ and the lightly damped natural roll mode $\omega_{n,\phi}$ ($\zeta_\phi \approx 4.9\%$, decay $\tau \approx 4.7\text{ s}$), exaggerating Wigley beam roll to `3.405` (and the chine reduction to `-61.6%`). Run to settled steady state (`19T–21T`, `max_rel_change <= 2%`), Wigley beam-sea Roll RAO settles at **`2.452`** and the flared hard-chine V-hull cuts it by **`-35.3%` (`2.452 → 1.586`)**.
- **Exact 6-DOF Symmetry Preservation & Simultaneous 6-Mode Excitation**:
  - In unlocked 6-DOF head waves ($\beta = 180^\circ$), port–starboard mirror symmetry holds Sway, Roll, Yaw, and lateral drift $\Delta\overline{F}_y$ to **`0.000`** with zero artificial DOF locks; in pure beam waves ($\beta = 90^\circ, \text{Fr} = 0$), fore–aft symmetry holds Surge, Pitch, Yaw, and longitudinal drift $\Delta\overline{F}_x$ to **`≤ 0.004`** (`+0.01 N`).
  - In bow-quartering oblique waves ($\beta = 135^\circ, \text{Fr} = 0.20$), **all 6 rigid-body DOFs oscillate simultaneously**, with settled Surge/Heave within `0.6%`/`4.1%` of strip theory and Roll settling at `2.908` vs. `1.732` linear STF.

---

## 6. Locked-2-DOF (`dof_mask = 20`) Head-Wave Wavelength Sweep — Wigley Hull IV Geometry (`128 × 64 × 20` 4-Wall Basin, Motions Settled)

> **Reference caveat:** This sweep uses the **Journée (1992) Wigley Hull IV geometry**, but **no Journée experimental towing-tank data is loaded or compared**. The "STF" column comes from `stf_strip_theory_rao` in `scripts/run_seakeeping_waves.py`, an in-repo closed-form analytical Lewis-form / Gerritsma–Beukelman approximation with empirical added-mass and wave-damping fits.
>
> **Mean-force caveat:** Only harmonic heave and pitch amplitudes are convergence-gated (`mean_forces_settled: false`). The calm-water drag tare ($R_{\text{calm}} = 14.223\text{ N}$ over the last `1 s` of a fixed `3.5 s` run) creeps `14.2 → 13.7 → 15.2 N` over `20 s`, so added drag $\Delta R_{AW}$ and $\sigma_{AW}$ are **not settled** across any row (e.g. `0.48 → 0.97 N` at $\lambda/L = 1.50$ and `3.27 → 3.78 N` at $\lambda/L = 1.25$ over full-length runs).

Towed at $\text{Fr} = 0.20$ ($U_0 = 1.0850\text{ m/s}$, $M = 150.0\text{ kg}$, $I_{55} = 84.375\text{ kg}\cdot\text{m}^2$, $A_0 = 4.0\text{ cm}$, $\gamma = 1.0$, fixed-`3.5 s` calm reference $R_{\text{calm}} = 14.223\text{ N}$, squat `-7.18 mm`, trim `+0.173°`) in the `3.20 m`-wide 4-wall absorbing basin (`basin164k`, `basin_stokes_4wall`), run until heave and pitch settle within `2%` over 3 consecutive periods:

| Hull & Wavelength Ratio $\lambda / L$ | Encounter $\omega_e$ (rad/s) | Settled Time / Periods | Upstream Gauge $A_{\text{up}}$ (mm) | Heave RAO $\vert z_{3a}\vert/A_{\text{up}}$ (VOF vs. in-repo STF) | Pitch RAO $\vert\theta_a\vert/(k A_{\text{up}})$ (VOF vs. in-repo STF) | Added Drag $\Delta R_{AW}$ (N) *(unsettled)* | $\sigma_{AW}$ (VOF vs. in-repo STF) *(unsettled)* |
|---|---:|---:|---:|---|---|---:|---|
| **Wigley IV** · $\lambda/L = 0.75$ | `8.03` | `7.83 s / 10T` | `39.9` | `0.244` vs. `0.022` (**`11.1×`**) | `0.184` vs. `0.124` (`+48.4%`) | `+3.27 N` | `1.75` vs. `0.98` |
| **Wigley IV** · $\lambda/L = 1.00$ *(Resonant $\sigma_{AW}$ peak)* | `6.37` | `7.89 s / 8T` | `39.9` | **`0.738`** vs. `0.729` | `0.905` vs. `0.785` (`+15.2%`) | `+10.39 N` | `5.56` vs. `5.16` |
| **Wigley IV** · $\lambda/L = 1.25$ | `5.27` | `9.54 s / 8T` | `40.3` | **`0.728`** vs. `0.801` (`-9.1%`) | **`1.047`** vs. `0.958` (`+9.3%`) | `+3.27 N` | `1.71` vs. `2.11` |
| **Wigley IV** · $\lambda/L = 1.50$ | `4.49` | `9.80 s / 7T` | `40.5` | **`0.699`** vs. `0.810` (`-13.7%`) | **`1.023`** vs. `1.016` (`+0.7%`) | `+0.48 N` | `0.25` vs. `0.90` |
| **Wigley IV** · $\lambda/L = 2.00$ *(Long-wave contour)* | `3.45` | `10.94 s / 6T` | `40.0` | **`0.822`** vs. `0.844` (`-2.7%`) | **`0.968`** vs. `1.071` (`-9.6%`) | `-0.80 N` | `-0.43` vs. `0.28` |
| **Flared V-Chine (`chine=0.75`, $B=0.7385\text{ m}$)** · $\lambda/L = 1.25$ | `5.27` | `8.34 s / 7T` | `40.3` | **`0.658`** vs. `0.692` (`-4.9%`) | **`0.893`** vs. `0.815` (`+9.5%`) | `+2.11 N` | `0.73` vs. `1.38` |

### Issue #76 Root-Cause Diagnosis & Honest Engineering Trade-Offs
- **Why the Old Narrow-Channel (`head102k`, `W = 1.60 m`) Sweep Overshot `2.2×` at $\lambda/L = 1.00$**:
  1. **Primary cause (~75% of excess): transverse tank-wall standing-wave resonance.** The old `160 × 32 × 20` channel had width $W = 1.60\text{ m}$ (`2.67 B`) with unabsorbed periodic/slip sides. Its first symmetric transverse sloshing mode ($k_y = 2\pi / W = 3.927\text{ rad/m}$) has finite-depth natural frequency $\omega_{\text{tank},1} = \sqrt{g k_y \tanh(k_y h)} = 6.13\text{ rad/s}$ ($h = 0.55\text{ m}$), sitting right next to the $\lambda/L = 1.00$ encounter frequency $\omega_e = 6.37\text{ rad/s}$. Radiated waves returned in phase (`~33–40 mm` `cos(2πy/W)` standing wave), canceling radiation damping and driving settled heave RAO to `1.586` (`γ = 0.45`) / `1.373` (`γ = 1.0`). At $W = 3.20\text{ m}$ ($h = 0.55\text{ m}$), the first symmetric finite-depth mode moves to `3.91 rad/s`, while the *second* symmetric mode ($k_y = 4\pi/3.20 = 2\pi/1.60$) still sits at `6.13 rad/s`; the wider tank responds far more weakly to it (`~0.78–0.80` without side absorbers, vs. `0.76` at `2.4 m` where no mode is near), and the **4-wall side absorbers are essential** to damp that mode and bring heave to `0.74` (with roughly `±7%` numerical sensitivity, consistent with the in-repo strip-theory approximation's `0.73` — not experimental validation). The old archived `4.5 s` number (`0.798`) was an unsettled transient cut off while heave was still growing ~27% per period.
  2. **Secondary cause (~25% of excess): acceleration low-pass filter (`γ = 0.45`).** Its restoring-force phase lag introduced negative damping ($\Delta\zeta_{\text{filter}} = -\tfrac{1}{2}\omega_n \Delta t (1-\gamma)/\gamma$), inflating settled heave from `1.373 → 1.586` in the narrow channel and `0.734 → 0.817` in the wide basin. Setting default `γ = 1.0` removes this bias cleanly with zero stability or clamp regressions.
  3. **Ruled out as the cause of the `2.2×` overshoot:** Moving-hull cut-cell water volume drift (`chi_old` follow-up) contributed only `-0.4%` beyond the `-0.9%` fixed-hull drift over `18 s` in the wide basin; pressure convergence (`60` vs. `18` sweeps) shifted settled heave by `< 1%`; and halving wave amplitude (`40 mm → 20 mm`) was linear to `2.5%` in the wide basin (`0.734` vs. `0.753`).
- **Remaining Numerical Uncertainty & Unconverged Quantities**:
  - **Timestep & domain sensitivity (`~±7%` at $\lambda/L = 1.00$):** `dt = 5 ms` is **not** fully time-converged—halving `dt` (`5 ms → 2.5 ms` at `γ = 1.0`) shifts wide-basin RAOs by `-6%` to `-7%` (putting $\lambda/L = 1.00$ heave near `0.68–0.69` and pitch near `0.84`). Widening the basin to `6.4 m` with the same absorbers gives `0.757` heave, and removing side absorbers at `3.2 m` gives `0.795`. Thus the nominal `0.738` vs. `0.729` difference should be read as `0.74` with roughly `±7%` numerical uncertainty, not `1%` accuracy.
  - **Coarse draft & short waves:** Across the 4 scored wavelengths (`λ/L ∈ [1.00, 2.00]`), `7/8` heave/pitch RAOs fall within `15%` of the in-repo STF fit (pitch at $\lambda/L = 1.00$ is `0.905` vs. `0.785`, `+15.2%`). At short waves (`λ/L = 0.75`), coarse draft resolution ($T/\Delta x = 3.75$ cells) and bow diffraction still yield `0.244` vs. `0.022` heave.
  - **Mean forces not settled:** Because the `3.5 s` calm tare and per-period mean horizontal forces are not gated and drift by `~1–2 N` over longer runs, all added-resistance ($\Delta R_{AW}$, $\sigma_{AW}$) and 6-DOF wave-drift values in §§5–6 are unsettled (and at $\lambda/L = 2.00$, the tiny `~0.2 N` theoretical added resistance is swamped by that drift, giving `-0.80 N`).

## 7. Long-Crested JONSWAP Irregular Head Seas (`160 × 32 × 20` Tank, Fr = 0.20)

The wave-maker kernels (`sk1b`, `sk2`, `sk3`, `sk4`, `sk5`) now take an extra `sea: SkSea = (enable, Arr[SkWaveComp, 32])`
argument: up to 32 linear finite-depth Airy components `((amp, (kx, ky)), (omega0, phase))` superposed on the primary
2nd-order Stokes wave, stretched by the total free surface. The 32-component sum runs only in wave-maker cells
(`if (spIn > 0)` compiles to a real branch), and each kernel evaluates only what it consumes (`stokesWaveAlpha` for
`sk1b`, `stokesWaveVel` for `sk2`/`sk5`, `stokesWavePrgh` for `sk3`/`sk4`). With `enable = 0` every kernel output is
bit-identical to the regular-wave pipeline (`problems.json` test B of each wave kernel is unchanged; test A drives a random 32-component directional sea).
The block is appended after `cfg`, so the host tail grows from 34 to 195 floats with all existing offsets unchanged; the
C99/Metal hosts advance `phase_i = omega_e,i t + eps_i` with `omega_e,i = omega0_i + kx_i u_inf`. Spectrum synthesis
lives in [`scripts/irregular_sea.py`](../scripts/irregular_sea.py); the campaign is
[`scripts/run_seakeeping_irregular.py`](../scripts/run_seakeeping_irregular.py) → [`irregular_results.json`](irregular_results.json).

**Sea:** JONSWAP Hs = 6.0 cm, Tp = 1.45 s (λp/L ≈ 1.05), γ = 3.3, 32 random-phase frequency-jittered components over
ω0 ∈ [0.65, 2.6] ωp (discrete Hs = 5.97 cm), 60 s records (12,000 steps), first 6 s discarded.
Apple M4 Max: **1.74 ms/step** (wave-only) / **1.96 ms/step** (with hull), i.e. ~21–24 s GPU per 60 s record
(idle machine; the timings in the checked-in JSON were re-recorded under concurrent CPU load).

- **C99 vs. Metal parity (10 steps, irregular sea + free heave/pitch):** max |Δ(α, χ, u)| = `1.3e-5`, max |Δp_rgh| = `3.1e-3 Pa`;
  host-advanced tail phases match ω_e t + ε to `4.4e-7 rad`.
- **Wave-only tank vs. analytic linear superposition** (deterministic sea, same points and times):

| Probe | Hs measured | Hs analytic | Ratio | Correlation | Lag | Encounter peak ω_e (meas / analytic) |
|---|---:|---:|---:|---:|---:|---:|
| Upstream (x = −1.825 m) | 5.51 cm | 5.90 cm | 0.934 | **0.991** | +5 ms | 6.68 / 6.68 rad/s |
| Midship lateral (x = +0.025 m) | 4.79 cm | 5.89 cm | 0.814 | **0.949** | −10 ms | 6.28 / 6.28 rad/s |

- **Wigley IV free heave + pitch in the same sea (archived `2026-12-20` run, stale on current code):** σ_heave = **7.48 mm** (linear STF × target spectrum: 7.22 mm),
  σ_pitch = **1.06°** (STF: 0.96°). The tank's numerical wave decay is strongly frequency dependent (midship amplitude
  ratio ≈ 0.88–0.96 in the response band vs. ≈ 0.65–0.77 in the short-wave tail), so the STF reference integrates each
  component against the sea actually measured at midship in the wave-only run (√(S_meas/S_ana) at its ω_e): 6.56 mm /
  0.87°, i.e. the archived `2026-12-20` run responded **+14% (heave) / +22% (pitch)** above strip theory, with H1 cross-spectral
  RAOs (coherence 0.83–0.99) of heave `0.84` / pitch `0.93` at λ/L ≈ 1.02 and heave `0.30` at λ/L ≈ 0.77.
  > **Staleness & narrow-tank caveat:** `scripts/run_seakeeping_irregular.py` still defaults to the narrow `1.6 m` `head102k` channel (`channel_head`) and hard-codes `gamma_relax = 0.45` (head) / `0.38` (basin), and its peak wavelength (λp/L ≈ 1.05) sits right near the `1.6 m` transverse tank resonance. Re-run on current code (post-PR #64), that narrow-tank case gives σ_heave ≈ `10.1 mm` (H1 heave RAO `1.11` at λ/L ≈ 1.02) rather than the archived `7.48 mm`, so §7's close agreement no longer reproduces and should not be compared against the wide-basin regular-wave results in §6 until `run_seakeeping_irregular.py` is updated (tracked in Issue #79).

### Limitations
- **Linear superposition only:** no 2nd-order bound sum/difference waves (set-down, bound long waves), so keep
  Hs/λp to a few percent. The primary 2nd-order Stokes wave remains available for regular-wave runs.
- **Numerical wave decay:** at dx = 5 cm the shortest components (λ ≈ 0.5 m ≈ 10 cells) decay along the tank, so the
  incident Hs at midship is 81% of target. Report responses against measured incident waves (as the H1 estimate does),
  or refine the grid / tune the spectrum upstream.
- **Long-crested, 32 components max:** `SkSea` has a fixed `Arr[_, 32]`. Short-crested (directional) seas use the
  same kernels with spread `(kx, ky)` but need the 4-wall basin and more components to be meaningful.

## 8. Short-Crested Irregular Seas in the 4-Wall Basin (`128 × 64 × 20`, `basin_stokes_4wall`)

`python3 scripts/run_seakeeping_irregular.py --tank basin` → [`irregular_basin_results.json`](irregular_basin_results.json).
Same JONSWAP sea and seed as §7 (Hs 6 cm, Tp 1.45 s, γ 3.3, Fr 0.20, 60 s records, first 6 s discarded). Short-crested seas
use cos-2s spreading D(θ) ∝ cos^(2s)(θ/2) with s = 8 by **single summation** (each of the 32 frequency components gets its
own direction, stratified-sampled from D): component headings 135° ± 27.6° (73°–191°). Directions are drawn after the
frequencies, amplitudes and phases, so `long_135` and `short_135` share the exact same (ω_i, a_i, ε_i) realisation and
differ only in heading (a paired A/B comparison of spreading). All four relaxation edges impose the full analytic sum, so
components enter from whichever sides they come from. Apple M4 Max: **3.6 ms/step** (43 s GPU per run).

- **C99 vs. Metal parity (10 steps, short-crested, full 6-DOF + mooring):** max |Δ(α, χ, u)| = `3.7e-6`, max |Δp_rgh| = `2.8e-3 Pa`;
  all six rigid-body DOFs agree to the precision of the trace output.
- **Wave-only basin vs. analytic superposition** (each sea has its own wave-only run):

| Sea | Probe | Hs ratio (meas / analytic) | Correlation | Lag |
|---|---|---:|---:|---:|
| Long-crested β = 180° | upstream (x = −1.975 m) | 0.934 | 0.992 | +5 ms |
| Long-crested β = 180° | midship (x = +0.025 m) | 0.847 (channel: 0.814) | 0.958 | 0 ms |
| Long-crested β = 135° | upstream | 0.951 | 0.994 | +5 ms |
| Long-crested β = 135° | midship | 0.906 | 0.986 | −5 ms |
| Short-crested β = 135°, s = 8 | upstream | 0.954 | **0.995** | +5 ms |
| Short-crested β = 135°, s = 8 | midship | **0.910** | **0.987** | 0 ms |

- **Wigley IV, full 6-DOF on the soft horizontal mooring (ω_moor = 1.15 rad/s), β = 135°.** CFD σ split into wave-frequency
  response and slow drift at midway between ω_moor and the lowest component encounter frequency (2.60 rad/s long-crested,
  2.34 rad/s short-crested; recorded in the JSON). Linear 6-DOF STF is summed over components at their own headings and
  scaled by that sea's own two-probe incident-wave ratio (0.928 long-crested, 0.932 short-crested):

| Mode | Long-crested: CFD σ (wave-freq) | STF | Short-crested: CFD σ (wave-freq) | STF | Slow-drift share (long / short) |
|---|---:|---:|---:|---:|---:|
| Surge | 5.82 (**2.05**) mm | 2.24 | 5.68 (**3.65**) mm | 2.80 | 88% / 59% |
| Sway | 5.28 (**2.61**) mm | 2.89 | 8.89 (**7.67**) mm | 10.51 | 75% / 26% |
| Heave | **9.85** mm | 10.03 | **9.98** mm | 9.46 | 0% |
| Roll | **1.89°** | 1.20° | **2.19°** | 4.18° | 0% |
| Pitch | **1.07°** | 1.08° | **0.92°** | 0.92° | 0% |
| Yaw | 0.58 (**0.41**)° | 0.35° | 0.56 (**0.37**)° | 0.51° | 49% / 55% |

**Reading the table**
- Heave and pitch agree with linear strip theory to within 6% in both seas.
- Long-crested roll is ~58% above STF, like the regular-wave oblique bias in §5.
- **Short-crested roll is dominated by two components.** 93% of the short-crested STF roll variance comes from the
  peak-energy component (ω0 = 4.23 rad/s) landing at β = 73° and another (ω0 = 4.80 rad/s) at β = 94°, both near roll
  resonance (ω_e ≈ 3.5–5.0 rad/s, linear RAO ≈ 4). The CFD responds at about half of that (2.19° vs. 4.18°), consistent with
  the viscous/nonlinear roll damping that linear STF lacks near resonance. The ratio therefore reflects which frequencies
  the 32 directional draws send to beam seas, not a converged short-crested statistic: an earlier unpaired realisation
  of the same seed (different ω/ε) gave CFD 3.44° vs. STF 2.21°.
- Surge, sway and yaw on the soft mooring contain a large **slow-drift** part, a 2nd-order difference-frequency response
  near ω_moor that linear STF cannot contain. Wave-frequency parts agree within ~10% (surge, sway) and +19% (yaw) for the
  long-crested sea; short-crested wave-frequency surge/sway/yaw differ from STF by +30% / −27% / −27%, again dominated by the
  few near-beam components.

### Limitations
- 32 components spread over both frequency and direction gives coarse directional statistics: one or two near-beam
  components near roll resonance can set the whole short-crested roll/sway/yaw σ. Longer records, more components or an
  ensemble of seeds are needed for converged short-crested σ.
- The basin interior is only ~4.8 × 2.0 m (1.6 L × 0.7 L), and the 0.6–0.8 m relaxation frames are thinner than the longest
  components (λ up to ~4.5 m), so long-wave absorption of the hull's radiated waves is imperfect.

---

## 9. Differentiable Finite-Re FSI Evolution (`@grad sk_evolve_two_level_fsi_f64`)

Upgraded from the PR #11 linear-Stokes prototype to finite-Re two-phase hydrodynamics in `lam_seakeeping/seakeeping.lay`, preserving full reverse-mode `@grad` differentiability through `Solver.evolve` + `Solver.pcg` + two-level `SDFBrick` `scatterAdd` AD:

- **Discrete Physics**:
  1. **Nonlinear Smooth-Upwind Advection & $C^\infty$ Algebraic VOF Interface Compression (`stdlib.cutcell.{cutAdvectUpwind,cutVofNormal,cutVofAdvectCompressStep}`)**: $C^\infty$-smooth velocity split $u^\pm = \tfrac{1}{2}(u \pm \sqrt{u^2 + \epsilon_u^2})$ ($\epsilon_u = 10^{-6}$) for both $(\mathbf{u}\cdot\nabla)\mathbf{u}$ momentum and VOF $\alpha$ transport, paired with a toggleable (`SkCutPhysCfg.cAlphaSmooth`) conservative donor–acceptor Weller / Olsson–Kreiss compressive flux $F_{L\to R} = c_\alpha \big(v_c^+ p_+(\alpha_L) p_+(1-\alpha_R) + v_c^- p_+(\alpha_R) p_+(1-\alpha_L)\big)$ weighted by symmetric cut-cell face apertures `ap` — preserves uniform fields identically, stays strictly bounded in $[0, 1]$ without hard clamping, recovers pure smooth-upwind identically when `cAlphaSmooth == 0.0`, and sharpens free surfaces at `1000:1` density ratio while conserving water volume.
  2. **Strictly SPD Variable-Density `p_rgh` Pressure-Poisson Projection (`Solver.pcg` + `stdlib.cutcell` Exact-Galerkin MG V-Cycle)**: Solves the Brinkman-consistent piezometric pressure equation ($p_{\text{rgh}} = p + \rho g (z - z_{\text{ref}})$) via `cutPoissonApply` preconditioned by a matrix-free 3-level Exact-Galerkin Geometric Multigrid V-Cycle (`cutMgVcycle3`, `tol = 1e-10`), preserving `Solver.pcg`'s single-solve IFT `@grad` adjoint while achieving matched face-mobility velocity correction for unconditional `1000:1` water-air and cut-cell stability at any still-water elevation $z_{\text{ref}}$. On the forward packed solver track, `sk4_prgh_poisson_pcg` pairs `cutPoissonApplyPeriodic` with the 4-level `cutMgVcycle4` preconditioner (`tol = 5e-7`), converging a `64×16×16` `833:1` cut-cell Wigley tank to **`4.20 × 10⁻⁷ <= 1e-6`** (`V1` residual gate) in `16` PCG iterations (vs. `3.69 × 10⁻¹` under 18 fixed Heavy-Ball Jacobi sweeps).
  3. **Decoupled `(bcTag, spongeW)` Contract & Smooth Wave Relaxation**: Discrete topology tags `bcTag: Buf[I32, N]` (`BcFluid = 0`, `BcWall = 1`, `BcAtmosphere = 2`, `BcOpenOutlet = 3`, `BcDirichletInlet = 4`) are decoupled from continuous signed relaxation weights `spongeW: Buf[F64, N]` (`smooth5(spongeW)` for incident 2nd-order directional Stokes + `reduce2d`-superposed linear Airy `seaComps` wave-makers; `smooth5(-spongeW)` for calm absorbing beaches, $C^2$-smooth at `0` and `±1` with in-loop phase advancement `t += dt`).
- **Verification & Physics Benchmarks (`scripts/validate_seakeeping_fsi.py`)**:
  - **Multi-Backend Parity**: `17/17` PASS `[vm]`, `16/17` PASS `[all]` (VM + C99 + `c-emu` `df64` + Apple Metal GPU across all 16 non-`sk5_vof_vel_step` kernels, including `sk4_prgh_poisson_pcg`, `sk_evolve_two_level_fsi_f64`, `sk_step_two_level_6dof_f64`, and `sk_evolve_two_level_6dof_f64`), and clean `lam compile -target swift` Swift 6 Metal bindings (`3,975` Metal stage shaders).
  - **Exhaustive G4 `@grad` AD**: `815/815` coordinates PASS (`med_rel = 0.00e+00`, `max_rel = 4.18e-08` vs `1e-4` G4 gate) with active VOF interface compression (`cAlphaSmooth = 0.75`), active incident Stokes + irregular-sea wave-maker (`spongeW > 0`), calm absorbing beach (`spongeW < 0`), and active H105 hydrofoils across `(pts, spongeW, alpha0, vel0, p0, dx, dt, phys, wave, seaComps, pool, coarse, brickGeom, pose, foils, epsSdf)`.
  - **Smooth VOF Interface Compression Sharpness & Volume Conservation (`Test 6`, `1000:1` density ratio, `g = 9.81`, `60` steps)**:
    - **Closed-Tank `1000:1` Free-Surface Gravity Wave Sloshing (`20×6×14`)**: Enabling `cAlphaSmooth = 1.0` vs `0.0` cuts interface width proxy $W_\alpha = \sum (1-\chi) f_m \cdot 4\alpha(1-\alpha)\Delta V$ by **`-23.2%`** (`1.6334 → 1.2543 m³`) and smeared cells (`0.05 < α < 0.95`) by **`-15.3%`** (`288 → 244`), stays strictly bounded (`α ∈ [1e-6, 1.000000]`, zero overshoot), and conserves water volume to **`|ΔV / V0| = 1.95 × 10⁻⁴ < 10⁻³`** (`V1` gate; vs `2.30 × 10⁻⁴` at `cAlphaSmooth = 0.0`).
    - **Open `1000:1` Towing + Incident Stokes Wave Propagation (`24×12×12`)**: Enabling `cAlphaSmooth = 1.0` vs `0.0` cuts $W_\alpha$ by **`-13.2%`** (`7.3036 → 6.3365 m³`) and smeared cells by **`-15.0%`** (`720 → 612`) with zero overshoot (`α ∈ [0.000000, 1.000000]`), while preserving hydrostatic rest on the Wigley hull (`|F_x| = 5.44 × 10⁻⁴ N < 10⁻² N`).
  - **3-Level Exact-Galerkin MG-PCG Speedup vs. Diagonal Jacobi (`sk_evolve_two_level_fsi_f64`, C99 `-O3`, `tol = 1e-10`)**:
    - `24×12×12` two-phase `1000:1` Wigley (20 steps): primal **`123.9 → 109.4 ms`** (`1.13×`), full `@grad` `.vjp` **`603.3 → 541.1 ms`** (`1.11×`), PCG iterations cut **`4.40×`** (`72.9 → 16.6` iters/step).
    - `28×16×16` two-phase `1000:1` Wigley (20 steps): primal **`319.3 → 242.4 ms`** (`1.32×`), full `@grad` `.vjp` **`1,573.9 → 1,218.2 ms`** (`1.29×`), PCG iterations cut **`5.30×`** (`102.4 → 19.3` iters/step).
    - `28×16×16` Sphere $Re = 6{,}000$ (`90` steps): primal **`1,334.8 → 1,010.4 ms`** (`1.32×`, up to **`1.62×`** at $Re = 12{,}000$), PCG iterations cut **`5.41×`** (`112.5 → 20.8` iters/step), with bit-identical `F_x`.
  - **Exact Open-Water Freestream Preservation (`chi = 0`)**: $|F_x| = 0.000\text{ N}$ at $U \in \{0.5, 1.5\}\text{ m/s}$.
  - **Finite-Re Quadratic Drag Scaling (`F_x ∝ U^2`, `28×16×16` Two-Level `SDFBrick` Sphere, $R = 0.30\text{ m}$, $\nu = 10^{-4}$)**: With interior-only Brinkman weighting `chiIn = smooth5(2*chi - 1)` and the unified momentum-consistent Angot/cut-cell force integral (`p_tot * grad(chi) + mu * |grad(chi)|/dx * (u - u_b) + chiIn * rho * (gammaBrink * (u - u_b) + (u - uPrev)/dt)`), $U \in \{0.5, 1.0, 1.5, 2.0\}\text{ m/s}$ ($Re = 3{,}000\text{–}12{,}000$) yields $F_x = 42.3,\; 165.4,\; 369.6,\; 655.5\text{ N}$ ($C_D = 1.20 \to 1.16$, `3.1%` spread, matching the tank control-volume momentum balance to ~2%), log-log exponent **`p = 1.9771`** (vs linear Stokes $p = 1.0$).
  - **Two-Phase `1000:1` Water+Air Free-Surface Wigley Hull (`g = 9.81`, open inlet/outlet/atmosphere)**: hydrostatic rest $|F_x| = 1.33 \times 10^{-4}\text{ N}$, towing drag $F_x(1.0\text{ m/s}) = 71.8\text{ N} \to F_x(1.5\text{ m/s}) = 174.4\text{ N}$ (`2.43×` vs $U^2 = 2.25\times$), heave-draft sensitivity $\Delta F_x(+0.12\text{ m}) = -61.16\text{ N}$, exact `zRef`-invariance under vertical shift to $z_{\text{ref}} = +0.75\text{ m}$, and phase-sensitive incident Stokes wave forcing (`98.2 N` calm sponge vs `112.5 N` at $\phi_0 = 0$ and `103.0 N` at $\phi_0 = \pi$).
- **End-to-End `@grad` Hull Shape & Pose Optimization (`scripts/optimize_hull_fsi.py`)**:
  - **Live VJP Speed & Accuracy (`24×12×12` grid, `12,288` fine `SDFBrick` coeffs)**: C99 `-O3` primal `204 ms`, full reverse-mode `sk_evolve_two_level_fsi_f64.vjp` `1,227 ms` (`6.00×` primal), matching central FD to `2.58e-9 .. 1.11e-7`.
  - **Demo 1 (Constant-Displacement 3D Free-Form `SDFBrick` Shape Optimization)**: Projected Sobolev gradient descent + 3D Sussman–Godunov Eikonal re-distancing ($|\nabla\phi| = 0.96$) morphs a blunt 3D sphere ($R = 0.28\text{ m}$) into a streamlined teardrop hull in `8` iterations, reducing drag **`419.67 N → 122.91 N` (`-70.7%`)** at exact constant 3D volume (`V / V_0 = 1.00000000`).
  - **Demo 2 (Two-Phase `1000:1` Free-Surface Wigley Hull Trim Optimization, `g = 9.81`)**: Adjoint `dPose` descent with implicit constant-displacement heave equilibrium on a resolved hull (`L = 2.0 m, B = 0.56 m, T = 0.36 m, dx = 0.22 m`) optimizes running trim **`-10.00° → +2.25°`** in `4` iterations (`dFx/d(trim) = +0.014 N/deg`), reducing drag **`136.01 N → 125.23 N` (`-7.9%`)**.
  - **Demo 4 (Coarse-Grid 3D H105 Hydrofoil `@grad dFoils` Check & Unconstrained Drag Demo, `--demo foil`, `foil_shape_opt.png`)**: Hybrid two-level `SDFBrick` Wigley hull + submerged analytic 3D H105 T-foil & vertical strut in two-phase `1000:1` free-surface towing (`24×12×14`, `dx = 0.22 m`, `U = 1.50 m/s`, `g = 9.81`, `40` steps; C99 primal `320 ms` / full `@grad` VJP `1,928 ms` = `6.03×`). Live VJP vs. Central-FD parity across all 5 active foil parameters (`pitch_rad`, `tMax`, `camberMax`, `cRoot`, `zRoot`) matches to **`5.75e-11 .. 3.42e-08`** (`< 1e-4` gate). On this coarse verification grid the root foil section is sub-cell thick (`0.52 → 0.20` cells), foil lift is not resolved, and no lift constraint is enforced, so the box-bounded projected gradient descent (`pitch ∈ [-6°, +8°]`, `tMax ∈ [0.09, 0.26]`, `camberMax ∈ [0.00, 0.06]`; `5` iterations to `AoA: +7.00° → +3.27°`, `tMax: 0.240 → 0.090` [lower bound], `camberMax: 0.050 → 0.060` [upper bound]; `F_x: 585.93 → 268.66 N`, foil+strut `437.85 → 120.58 N`; total `F_z: 2210.20 → 2039.48 N`, foil+strut `dF_z: +985.36 → +814.64 N`) is a grid-dependent gradient-descent check rather than a converged hydrodynamic design.
- **Forward 6-DOF Hybrid Two-Level Craft Runner (`scripts/run_seakeeping_waves.py --two-level-craft / --with-foils`)**:
  - Opt-in driver (default OFF so bare-hull Wigley benchmarks remain unchanged) running the standard `22`-dispatch `SCHEDULE` with `sk0_sdf_hull` replaced by `sk0_sdf_two_level_craft` (`SDFBrick` Wigley IV hull + up to 4 analytic 3D H105 hydrofoil/strut appendages) on both C99 and Apple Metal (`160×32×20 = 102,400` cells).
  - **Verification (`--with-foils`, default `1,000` steps on Metal)**: Calm hydrostatic buoyancy `1,509.46 N` bare two-level vs. `1,471.50 N` analytic (`+2.58%`); `1,590.41 N` (`+80.96 N`) with submerged H105 T-foil & strut. 10-step (`220`-dispatch) C99 vs. Metal parity on the foil craft reaches `max|α, χ, u| = 7.510e-06`, `max|p_rgh| = 3.410e-03 Pa` (`0` faults, `0` NaNs, `0` limit hits). Over `1,000` steps (`5.00 s`, `1.81` hull lengths, second-half averages) of `Fr = 0.20` free-heave/pitch calm-water towing on Metal (`0.78 s` bare / `0.95 s` foil GPU time; `0` faults, `0` NaNs, `0` limit hits), adding the T-foil & strut changes mean drag `15.865 N → 48.663 N` (`+32.798 N`), mean heave `-16.60 mm → -14.80 mm` (end `-18.46 → -17.61 mm`), and mean trim `+0.223° → +0.893°` (end `+0.184° → +0.889°`).

---

## 10. In-Kernel 6-DOF Rigid-Body FSI Inside `Solver.evolve` (`sk_step_two_level_6dof_f64`, `@grad sk_evolve_two_level_6dof_f64`)

Completes the Issue #22 unification of forward and differentiable two-phase cut-cell CFD by moving the full 6-DOF quaternion rigid-body integrator (`stdlib/rigid6dof.{lam,lay}`) and live moving-hull FSI coupling inside `Solver.evolve`:

- **Pure `.lam`/`.lay` Semi-Implicit 6-DOF Rigid-Body Integrator (`stdlib/rigid6dof.{lam,lay}`)**:
  - Semi-implicit Euler principal-axis quaternion Newton–Euler equations (`vNew = v + a*dt; pRaw = p + vNew*dt`; `wbNew = wb + alpha*dt; dq = exp(wbNew*dt)`; symplectic for translation and single-axis rotation) with explicit gravitational weight `-mass * gravity`, non-silent translational position-limit hit accounting (`limitHits: I32` in `Rigid6State` and `SkCut6DofOut`), reference-anchored `cgRef` displacement clamping and soft horizontal mooring springs (`omegaMoor`, exact `sqrt`-free damping `2*0.42*1.25*mass*omegaMoor` for $C^\infty$ `@grad`), 4th-order Taylor SO(3) exponential map (`quatExpBody`, exact at `th2 <= 1e-16`), locked-axis zero-mass/inertia denominator guards, and per-DOF bitmask locking (`dofMask`: bits `1,2,4` = world `x,y,z`; bits `8,16,32` = body `roll,pitch,yaw`).
  - **Integrator Dynamics & Weak-Coupling Trade-Off**: At `gammaRelax = 1.0`, semi-implicit Euler is symplectic for translation and single-axis rotation with exact zero first-order numerical damping on undamped harmonic oscillators (`zeta = 0`, verified in `std19_rigid6dof`, eliminating the `-0.25 * omega * dt` growth of explicit trapezoidal updates; torque-free 3-axis asymmetric-body rotation retains $O(\Delta t)$ secular energy/angular-momentum drift from the explicit gyroscopic term while unit-quaternion norm is held to `1e-16`). Under weak (explicit, non-sub-iterated) FSI coupling, bodies whose added mass $A_{33} \approx M$ require `gammaRelax < 2/(1 + A_{33}/M)` for heave stability, which introduces first-order negative damping bias `zeta_bias = -0.5 * omega * dt * (1 - gammaRelax) / gammaRelax` (reported explicitly alongside measured damping).
- **Coupled Moving-Hull Cut-Cell FSI (`sk_step_two_level_6dof_f64` & `@grad sk_evolve_two_level_6dof_f64`)**:
  - Re-evaluates hybrid `TwoLevelBrick` + analytic 3D H105 hydrofoil `chi`, advective-form upwind VOF advection (`a_f * u * (q_i - q_nbr)`) + $C^\infty$ interface compression (no solid-cell `chi^2` `alpha` blending; exterior water conservation is measured empirically via `sum(fm * (1 - chi(pose)) * alpha)` rather than structurally exact by flux divergence), interior-only moving-hull Brinkman velocity penalization (`chiIn = smooth5(2*chi - 1)`, zero for `chi <= 0.5` like `seakeeping.lam`) toward `u_b = v_cg + omega x (x - cg)`, moving-hull piston face fluxes `cutPrghRhsMoving` (`(nw_i*nw_j - apP_f) * 0.5*(u_b,i + u_b,j)`), 3-level Exact-Galerkin MG-PCG pressure projection, and one unified momentum-consistent Gauss–Green + interior Angot/Brinkman 6-wrench integral `fm * (p_tot * grad(chi) * dV + mu * |grad(chi)| * (dV/dx) * (u - u_b) + chiIn * rho * dV * (gammaBrink * (u - u_b) + (u - uPrev)/dt))` across `sk_evolve_two_level_fsi_f64`, fixed-pose (`dofMask == 0`), and free-motion (`dofMask != 0`) modes.
- **Verification & Physics Benchmarks (`stdlib/tests.lay` + `scripts/validate_seakeeping_6dof.py` + `validation/baselines.json`)**:
  - **Stdlib & Multi-Backend Parity**: `std19_rigid6dof` passes `4/4 [all]` and G4 `@grad` (`51` coords, `med_rel = 2.92e-12`, `max_rel = 1.29e-08`); both 6-DOF seakeeping kernels pass `lam check -backend all` (VM + C99 + `c-emu` `df64` + Apple Metal GPU, `tol = 1e-10`), `check_all.py` passes all `16/16` corpora (`124` fixture-verified + `3` compile-verified = `127` entrypoints), `check_fixtures.py` passes `10/10`, and `SeakeepingKernels.swift` + `LaminateRuntime.swift` (`3,975` Metal stage shaders) typecheck cleanly under Swift 6.
  - **Exhaustive G4 `@grad` AD**: **`846/846` coordinates PASS** on `sk_evolve_two_level_6dof_f64.vjp` (`med_rel = 0.00e+00`, `max_rel = 1.75e-07` vs `1e-4` G4 gate) across `(pts, spongeW, alpha0, vel0, p0, rigid0, dx, dt, phys, wave, seaComps, rigidCfg, pool, coarse, brickGeom, pivot, demiOff, foils, epsSdf)` with `dofMask = 63`, explicit `gravity`, active `cAlphaSmooth = 0.75`, active Stokes+irregular sea, and active H105 hydrofoils.
  - **Cross-Kernel Unified Force, Offset-CG, Zero-Denom, Gravity & `limitHits` (`Test 1`)**: `sk_evolve_two_level_fsi_f64` vs `sk_step_two_level_6dof_f64` (`dofMask = 0` and `dofMask = 32`) stationary drag `F_x = 59.190485 N` (`|fsi - m0| = 0.000e+00`, `|m0 - m32| = 2.842e-14`, `pose_drift = 0.000e+00`), offset world `CG = (2.15, -1.50)` locked-axis drift `0.000e+00`, zero mass/inertia on locked axes `fault_bits = 0x0`, explicit `-m*g` draft sensitivity (`z(120 kg) = +0.0090 m` vs `z(240 kg) = -0.0028 m`), and non-silent `limitHits = 3` on a `2 mm` heave clamp.
  - **Step-vs-Evolve Equivalence (`Test 2`, `dofMask = 63`)**: Host-looped `sk_step_two_level_6dof_f64` matches `sk_evolve_two_level_6dof_f64` to `cg_diff = 0.00e+00`, `rpy_diff = 1.39e-17`, `meanF_diff = 2.27e-13`, `limitHits = 0/0`.
  - **Journée (1992) Wigley IV Calm-Water Free Roll Decay & Exterior Water Conservation (`Test 3`, `phi0 = 10°`, `dofMask = 12`, `dx = 0.08 m`, `dt = 0.008 s`, `gammaRelax = 0.85`, `gammaBrink = 400`, `450` steps)**: Closed-tank physical water volume outside the hull (`sum(fm * (1 - chi(pose)) * alpha)`) holds to **`|ΔV_ext/V0| = 3.70 × 10⁻⁵`** (`dofMask = 32`, `200` steps), **`5.68 × 10⁻⁵`** (`dofMask = 12` roll decay, `450` steps; `limitHits = 0`, `max|heave| = 0.07 cm`), and **`7.16 × 10⁻⁴ <= 10⁻³`** over a full cell of forced vertical heave descent (`100` steps, `z = -0.080 m`, where raw `sum(fm * alpha)` shifts by `2.35%` from swept hull volume); restoring moment `M_x(10°) = -20.78 N·m` (analytic `-24.21 N·m`, `14.2% <= 20%`); damped roll extrema `-7.36° → +5.84° → -4.08° → +3.26°`, natural period **`T_d = 1.632 s`** (analytic `1.503 s`, `8.6% <= 15%`), measured damping **`zeta = 0.0736`** (semi-implicit integrator bias `-0.0027`, inferred fluid damping **`zeta_fluid = 0.0764`**).
  - **Coarse-Grid Wave Response Smoke Test (`Test 4`, Wigley IV `30×14×12`, `dx = 0.22 m`, `420` steps = `6.30 s`, post-`2.55 s` detrended harmonic projection, `gammaRelax = 0.75`, `limitHits = 0`)**: Smoke test verifying wave-driven motion clearly above the calm control (in-repo linear STF strip-theory fit values printed for fine-grid context, not as coarse-grid tolerances): calm control `heave_RAO_ctrl = 0.0219`, `pitch_RAO_ctrl = 0.0184`; head-sea (`180°`) `heave_RAO = 0.381` (**`17.4×` calm**; in-repo STF fit `0.801`), `pitch_RAO = 0.424` (**`23.1×` calm**; in-repo STF fit `0.958`), `max|heave| = 7.76 cm < 14 cm`, diagnostic coarse-grid `dFx = +15.67 N` (`88.48` vs `72.81 N`); oblique-sea (`135°`, 6-DOF moored) `roll_amp = 2.692°` (in-repo STF fit `10.02°`), `heave_RAO = 0.172 > 0.04` (in-repo STF fit `0.877`), bounded `max|surge| = 0.345 m`, `max|sway| = 0.206 m`, `max|heave| = 0.066 m`.
  - **Irregular Directional JONSWAP / Buoy-Spectrum 6-DOF Wave Response (`Test 5`, `seaEnable = 1`, `K = 32`, `420` steps, `limitHits = 0`)**: Fits JONSWAP `(Hs, Tp, gamma, beta_deg, spread_s)` from a 46-bin directional ocean buoy spectrum (`scripts/irregular_sea.py` supporting NDBC `.data_spec`/`.swden`/`.swdir`/`.swr1` with timestamp-matched pairing, `>= 999` missing-marker filtering & archived 100× `.swr1` scaling, CSV, and scalar/array Sofar Spotter & CDIP JSON with optional Froude scaling and direct NaN-safe empirical bimodal mode, `R² = 0.99999`), verifies exact step-vs-evolve parity (`cg_diff = 0.00e+00`), and rolls out `420` moored 6-DOF steps (`sigma_heave = 0.57 cm` [`3.0×` calm], `sigma_roll = 2.74°`, `sigma_pitch = 0.33°` [`2.9×` calm], `max|heave| = 6.7 cm`).
- **Coupled 6-DOF Wave Seakeeping & H105 Stabilizer Foil `@grad` Optimization (`scripts/optimize_hull_fsi.py --demo seakeeping`)**:
  - Uses a positively stable widened hull (`L = 2.0 m, B = 0.72 m, T = 0.20 m, piv_z = -0.32 m`, verified calm `5.0° → +2.04°` righting in `0.5 s`), explicit `gravity = 9.81`, upright initial release (`roll0 = 0°`), `55`-step (`1.10 s`) pre-initialized wave rollout (line search rejects and halves step on any `limitHits > 0` or kernel fault), and zero-wave calm control (`RMS roll = 0.000°` calm vs `3.30°` regular / `2.16°` JONSWAP wave). *(Note: `1.10 s` is a compact optimization-horizon rollout demonstrating live end-to-end 6-DOF VJP descent rather than a stationary multi-minute sea-state average.)*
  - **Regular Oblique Waves (`20×12×10`, `55` steps, `beta = 135°`)**: C99 primal **`244 ms`**, full 6-DOF reverse-mode VJP **`2,253 ms`** (`9.25×` primal), matching central FD to **`1.40e-10 .. 3.58e-09`** across all 5 design variables (`twist_deg`, `chord_m`, `camber`, `mount_x`, `trim_deg`) and top active 3D `SDFBrick` `pool` coefficient (`1.40e-10`), cutting `J` by **`-13.0%`** (`78.40 → 68.19`, RMS heave `3.33 → 2.94 cm`, RMS roll `3.30° → 2.89°`, RMS pitch `5.92° → 5.65°`).
  - **Short-Crested JONSWAP & Buoy-Spectrum Mode (`--jonswap` / `--buoy-spec`, `K = 24` directional `cos-2s` `s = 8.0` × `2` random-phase seeds, 4-wall relaxation perimeter)**: Multi-seed averaged `@grad` VJP matches central FD to **`1.16e-10 .. 7.44e-09`** across all 5 foil/trim parameters + `SDFBrick` `pool` (`1.16e-10`), cutting coupled 6-DOF seakeeping objective `J` by **`-23.6%`** (`37.32 → 28.53`, RMS roll `2.16° → 1.75°`, RMS pitch `4.08° → 3.47°`, RMS heave `1.34 → 1.19 cm`).
