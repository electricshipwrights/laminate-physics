# Laminate `seakeeping` — 3D 6-DOF Two-Phase VOF + Stretched Hybrid `k-ω SST` / MYC-PLIC + `@grad` FSI + STF Strip Theory

> **Provenance & freshness note:** Package source spans `seakeeping.lam` (`2,866` lines / `2,501` SLOC), `seakeeping.lay` (`2,974` lines / `2,774` SLOC; `32` entrypoints, `67` cases), `seakeeping_fsi_grad.lay` (`1,094` lines / `965` SLOC; `5` entrypoints, `5` cases, PR #195), and `seakeeping_strip.lay` (`775` lines / `615` SLOC; `4` entrypoints, `4` cases, PR #182) — **`7,709` total lines (`6,855` SLOC) across `41` checked entrypoints (`76` fixture cases)**. Section 1 summarizes the current architecture and PR #158–#257 upgrades (Journée `3.75 cm` `10/11`, 5-level MG / 8-level MG-PCG, `k-ω SST`, MYC-PLIC, CFL-adaptive VOF, stretched grids, dynamic VOF dilatation masking, Stage-2 hybrid kernels, HullWave→VOF warm-start, Rust `seakeeping.fsi_opt`, and A3 `solution_verification` `6/6`); Sections 2–8 document the detailed Laminate v2 regular/irregular basin benchmarks (`seakeeping_results.json`, `irregular_results.json`, `irregular_basin_results.json`); Sections 9–10 cover the `@grad` FSI / 6-DOF kernels in `seakeeping_fsi_grad.lay`.

## 1. Current Laminate v2 Source, Capabilities & Verification Ledger (`lam_seakeeping/`)

| Metric | Value |
|---|---|
| Current Laminate v2 Source Size | **`6,855` non-blank, non-comment SLOC** (`7,709` total lines): `seakeeping.lam` (`2,501` SLOC / `2,866` lines) + `seakeeping.lay` (`2,774` SLOC / `2,974` lines, `32` entrypoints, `67` cases) + `seakeeping_fsi_grad.lay` (`965` SLOC / `1,094` lines, `5` entrypoints, `5` cases, PR #195) + `seakeeping_strip.lay` (`615` SLOC / `775` lines, `4` entrypoints, `4` cases, PR #182) |
| Multi-Backend Verification | **`41/41` entrypoints (`76/76` test cases) PASS** `lam check -backend vm,c,c-emu,metal` (VM + IEEE C99 `-O3` + `c-emu` `df64` + live Apple Silicon Metal GPU) |
| Pressure Projection & Free-Surface VOF (`#158`, `#162`, `#197`, `#202`, `#225`) | Sync-free 5-level Exact-Galerkin MG (`sk4_prgh_mg`, `sk4_stretched_prgh_mg`: `1.77 ms/step`, `8.3×` faster than PCG) & 8-level FV-scaled MG-PCG (`sk4_prgh_poisson_pcg`, `sk4_stretched_prgh_poisson_pcg`); start-of-step consistent **3D Geometric MYC-PLIC** (`sk1_{stretched_,}plic_advect`) & CFL-adaptive VOF (`sk5_{stretched_,}vof_vel_step`, `Co_face ≤ 2.64` unclipped); dynamic VOF dilatation masking (`#225`) |
| Turbulence, Stretched Grids, Stage-2 Hybrid & Warm-Start (`#196`, `#209`, `#229`, `#231`, `#252`, `#262`) | Two-equation **Menter (2003) `k-ω SST`** with Larsen–Fuhrman (2018) wave limiter & Egorov (2004) free-surface damping (`sk2_{stretched_,}mom_sst_{predict,visc}`: **`99.6%`** 60 s JONSWAP `H_s` retention, zero blowup); rectilinear stretched grids (`sk0..sk6_stretched_*`); **Stage-2 hybrid stretched kernels** (`sk2_stretched_mom_sst_hybrid_predict`, `sk6_stretched_forces_moments_hybrid`, `#229`); **HullWave→VOF warm-start** & dual-focus catamaran bridge (`#231/#252/#262`, Rust `seakeeping.multifidelity`: `1.23×` settling speedup, `-73%` early heave overshoot) |
| Differentiable FSI & Frequency-Domain Strip Theory (`#182`, `#195`, `#257`) | Dedicated `seakeeping_fsi_grad.lay` (`5` entrypoints, native Rust `seakeeping.fsi_opt` optimization op in `#257`) and `seakeeping_strip.lay` (`4` entrypoints, `3` `@grad`, `1,024`-query 6-DOF RAO polar in `2.9 ms` on Metal `df64`, `179.9×` GPU speedup) |
| Deep-Water Journée (1992) EFD & A3 Solution Verification (`#183`, `#253`) | **Journée Table 8-IV Wigley IV EFD (`dx = 3.75 cm`, `--strict`)**: **`10/11` `S1` targets MET** (`4/4` heave `≤ 4.6%`, `3/4` pitch `≤ 8.3%`, `3/3` `σ_aw ≤ 8.6%`, `F_z +0.66%`). **A3 `solution_verification` (`scripts/validate_solution_verification.py`, `6/6` MET)**: standing wave `E_tot/E_0 = 0.9662` (`-3.4%`, GCI `±3.67%`), KE GCI `±5.04%`, iterative `sk4_prgh_mg` vs MG-PCG sensitivity `9.63e-5`, temporal `dt` vs `dt/2` `9.28e-4`, max `|dVol| = 4.63e-5` |
| Cell & Config Layout (Uniform/Stretched VOF Pipeline) | `17`-float `SkCell` (`68 B/cell`) / `20`-float `SkSCell` (`80 B/cell`, stretched `dxyz`) + `31`-float `Cfg` (`Sim6`, `Wave6`, `Hull19`) + optional `SkSea` irregular-sea tail + optional persistent `(k, ω)` SST buffer |

### Analytic `SE(3)` 3D Hull SDF + 5×5 Geometric Cut-Cell Apertures + TVD/Vreman-Spalding 6-DOF FSI Architecture
1. **Zero-Lookup Analytic `SE(3)` Quaternion Hull SDF & 5×5 Sampled Geometric Face Apertures (`@sk0_sdf_hull`)**: Hoists the unit quaternion $\mathbf{q} = (q_w, q_x, q_y, q_z) \in S^3 \mapsto R^T(\mathbf{q}) \in SO(3)$ and hull geometry reciprocals outside `map`, evaluating Sampson-normalized signed distance $\phi(\mathbf{x}_b)$ and smooth solid fraction $\chi \in [0, 1]$ ($\epsilon = 0.85\thinspace\Delta x$). On shell cells ($|\phi| < 1.25\thinspace\Delta x$, fast early-out outside), a single-dispatch 5×5 quadrature loop evaluates exact east-face openings `(openX, openY, openZ)` with `y`-paired symmetric accumulation and exact midpoint `yFace = 0.5*(pos.y + yNext)` for bit-exact port/starboard symmetry.
2. **Sharp Cut-Cell 2nd-Order TVD Momentum, Vreman SGS + Spalding Wall Law & Moving-Boundary VOF (`@sk2`–`@sk5`)**:
   - Active fluid cells (`phi > -0.45 * dx`) use sharp stored face apertures (`skFaceOpenP`, `skFaceOpenVof`, `skFaceHullAp`) and open cell volume fraction `skCellVolFrac(chi) = max(1 - chi, 0.10)`, replacing smeared interior Brinkman drag with hard rigid-body velocity enforcement strictly on inactive solid cells (`phi <= -0.45 * dx`).
   - `@sk2_mom_sa_predict` upgrades momentum advection from 1st-order upwind to 2nd-order Van Leer TVD Lax–Wendroff (`skTvdLwFaceVec3`, restoring stern pressure recovery), combined with Vreman SGS eddy viscosity and a Spalding (1961) wall-law floor on `phi > 0` boundary cells.
   - `@sk3_prgh_rhs_init` injects exact 6-DOF moving-hull piston fluxes `(opTank - opP) * u_body`; `@sk4_prgh_poisson` runs `18` Heavy-Ball `833:1` variable-density `p_rgh` sweeps; `@sk5_vof_vel_step` couples 2-pass Zalesak-MULES / 3D CICSAM VOF advection with the OpenFOAM `SuSp` moving-boundary Reynolds-transport correction `-aCur * divPhi` (eliminating submerged air ingestion under moving hulls and improving `seakeeping_physics_test` `moving_pose` volume drift from `-1.4e-2` to `+6.6e-4`) and aperture-normalized velocity correction (`wt = max(opP + opM, 1.0)`, preserving full moving-boundary normal velocity at hull-adjacent cells).
3. **Directional Oblique `waves2Foam` 2nd-Order Stokes Wave-Maker & 4-Wall Absorbing Basin**: Supports arbitrary 2D horizontal wavevectors $\mathbf{k} = (k_x, k_y) = k(\cos(180^\circ-\beta), \sin(180^\circ-\beta))$ on both the `160 × 32 × 20` head-wave channel (`head102k`), the wide `128 × 64 × 20` 6-DOF basin (`basin164k`: `6.4 m × 3.2 m × 1.0 m`, $h = 0.55\text{ m}$), and the opt-in Delft-scale open-water calm-drag grid (`delft553k`: `160 × 96 × 36`, `8.0 m × 4.8 m × 1.8 m`, $h = 1.40\text{ m}$).
4. **3D FVM-Telescoping 6-Wrench Reducer & Quaternion Newton–Euler Host Integrator (`@sk6_forces_moments`)**: Integrates exact Newton's 3rd law FVM-telescoping pressure force (`dOpCraft`), `z_ref`-invariant waterplane interface jump, smooth-`chi` Archimedes buoyancy, and Newton's 3rd law Spalding wall-shear friction, with exact `y`-mirror involution pairing prior to GPU parallel workgroup reduction (`Fy = +0.0000 N` on symmetric flows). Coupled in zero-copy Apple Metal unified memory to a quaternion Newton–Euler integrator with soft horizontal carriage mooring ($\omega_{\text{moor}} = 1.15\text{ rad/s}$) and per-hull Munk yaw-stability compensation (`k_munk = 135.0 N·m/rad` for Wigley IV at `Fr = 0.20`, default `0.0`).

---

## 2. Analytic `SE(3)` SDF Smooth Cut-Cell vs. Binary Voxel 6-DOF Hydrostatics (`102,400`-Cell 3D Grid)

Evaluated directly via compiled `@sk6_forces_moments` on the `160 × 32 × 20` ($\Delta x = 5.0\text{ cm}$) 3D mesh for **Journée (1992) Wigley Hull IV** ($L = 3.00\text{ m}, B = 0.60\text{ m} = 12\Delta x, T = 0.1875\text{ m} = 3.75\Delta x$, CG at design waterline $z_{\text{cg},0} = 0 \implies GM_T = +0.0943\text{ m}$, exact $\rho_w g \nabla_0 = 1,471.50\text{ N}$, exact $C_{33} = 11,772.0\text{ N/m}$, exact $C_{44} = 138.70\text{ N}\cdot\text{m/rad}$):

| 6-DOF Hydrostatic Quality Metric (`dx = 5.0 cm`) | Exact Analytical | Smooth `SE(3)` SDF + 5×5 Aperture Cut-Cell ($\epsilon = 0.85\Delta x$) | Binary Voxel Staircase | Improvement |
|---|---:|---:|---:|---|
| Calm Buoyancy $F_z(0)$ | `1,471.50 N` | `1,500.66 N` (`+1.98%`) | `1,493.26 N` (`+1.48%`) | Comparable static volume |
| **Roll Metacentric Stiffness $C_{44}$ at $\phi = 5.0^\circ$ Heel** | **`138.70 N·m/rad`** | **`136.11 N·m/rad` (`-1.87%`)** | `111.51 N·m/rad` (`-19.6%`) | **`10.5×` more accurate transverse $GM_T$ stiffness** |
| **Spurious Lateral Force $F_y$ at $\phi = 5.0^\circ$ Roll** | `0.0000 N` | **`+0.0000 N`** | `+0.0000 N` | Exact hydrostatic cancellation (`dOpCraftY`) |
| Spurious Longitudinal Force $F_x$ at $\theta = 3.0^\circ$ Pitch | `0.0000 N` | **`+0.0000 N`** | `+0.0000 N` | Exact hydrostatic cancellation (`dOpCraftX`) |
| Sub-Cell Heave Stiffness $C_{33}(\delta z)$ Range ($\delta z \in \pm 0.5\Delta x$) | `11,772 N/m` | **`[9,200, 12,716] N/m`** (`1.38×` span) | `[5,886, 31,392] N/m` (`5.33×` span) | **Eliminates `5.3×` voxel layer-popping spikes** |

---

## 3. Apple Metal GPU Throughput & 10-Step Full 6-DOF Oblique-Wave C99/Metal Parity

- **Uncontended Throughput Cost vs. Prior Brinkman Pipeline (`basin164k`: `128 × 64 × 20 = 163,840` cells, `2,785,280` state floats, `22` pipeline stages/step, Apple M4 Max)**:
  - Uncontended steady-state GPU cost is **`~1.76–1.84 ms/step`** (`~55–63%` slower than the prior `1.13 ms/step` 13-float Brinkman pipeline, reflecting `+31%` cell state bandwidth `52 → 68 B/cell`, 5×5 face-aperture sampling in `sk0`, and the 2nd-order TVD + Vreman 2-hop stencil in `sk2`).
  - **Committed JSON timings (`seakeeping_results.json`)**: `36,262` total fluid steps (`797,764` GPU dispatches across 14 runs) completed in `70.86 s` GPU time (`1.95 ms/step` mean; the calm-water and wave cases range `1.71–2.08 ms/step`).
- **10-Step (`220`-Stage) Full Unlocked 6-DOF (`dof_mask = 63`) Oblique-Wave ($\beta = 135^\circ$) C99 vs. Metal Parity (`163,840` cells = `2,785,280` state floats, `γ = 1.0`)**:
  - Kinematic & VOF fields (`alpha, nu_t, bc, phi, chi, u, v, w`): **`max_abs = 1.103 × 10⁻⁶`**, `mean_abs = 1.365 × 10⁻⁸`.
  - Dynamic pressure `p_rgh`: **`max_abs = 3.024 × 10⁻³ Pa`**.
  - Coupled 6-DOF trajectory `(x_cg, y_cg, z_cg, roll, pitch, yaw)`: **`max |Δpos| = 0.0000 mm`**, **`max |Δatt| = 0.0000°`**.

---

## 4. 6-DOF Calm-Water Free Roll Decay (`128 × 64 × 20` Basin, 4-Wall Absorbing Beach, `γ = 1.0`)

Released from an initial heel angle $\phi_0 = +10.0^\circ$ in still water ($A_0 = 0, U_0 = 0$, `dof_mask = 28`: free heave + roll + pitch, `700` steps = `3.50 s`, 4-wall calm absorbing beach, unfiltered acceleration $\gamma = 1.0$) at constant displacement $\nabla_0 = 0.150\text{ m}^3$ ($M = 150.0\text{ kg}$):

| Hull Form (`M = 150.0 kg`) | Beam $B$ (m) | Analytical $GM_T$ (m) | Analytical $T_{n,\phi}$ Est. (s) | VOF Measured $T_{n,\phi}$ (s) | Log-Decrement Damping $\zeta_\phi$ | Roll Extrema Sequence Across `3.50 s` (deg) |
|---|---:|---:|---:|---:|---:|---|
| **Round-Bilge Wigley IV (`chine = 0.00`)** | `0.6000` | `+0.0943` | `1.503 s` | **`1.532 s` (`+1.9%`)** | **`0.0305`** (`3.05%`) | `+10.00° → -9.33° → +8.42° → -7.62° → +6.85°` |
| **Flared Hard-Chine V-Hull (`chine = 0.75`)** | `0.7385` | `+0.2419` | `1.155 s` | **`1.286 s` (`+11.4%`)** | **`0.0734`** (**`2.41×` Wigley**) | `+10.00° → -8.54° → +6.54° → -5.15° → +4.08° → -3.23°` |

> **Integrator bias & instrumentation (`REVIEW.md` P1-8):** Runs default to $\gamma = 1.0$ ($\Delta\zeta_{\text{filter}} = 0$) and record `position_limit_hits = 0` across all runs. Only the explicit trapezoidal half-step lag remains ($\Delta\zeta_{\text{total}} \approx -\tfrac{1}{4}\omega_n \Delta t$, giving lag-adjusted estimates `0.0356` vs. `0.0796`). Removing smeared Brinkman damping lowered artificial roll damping on the smooth round-bilge Wigley hull (`0.0492 → 0.0305`) while increasing the hard-chine damping separation (`1.77× → 2.41×`).

---

## 5. Full Unlocked 6-DOF Directional Wave Heading Sweep ($\beta = 180^\circ, 135^\circ, 90^\circ$ on `128 × 64 × 20` Basin, Motions Settled)

All 6 DOFs unlocked (`dof_mask = 63`, $\gamma = 1.0$, soft horizontal carriage mooring $\omega_{\text{moor}} = 1.15\text{ rad/s} \ll \omega_e$ with Wigley-specific forward-speed Munk yaw-stability compensation `k_munk = 135.0 N·m/rad`, 4-wall directional `waves2Foam` Stokes relaxation basin, $\lambda / L = 1.25$ [$\lambda = 3.75\text{ m}, k = 1.6755\text{ rad/m}$], nominal $A_0 = 3.5\text{ cm}$), run until every excited harmonic motion DOF settles within `2%` over 3 consecutive wave periods (`11T–20T`, `14.3–36.4 s`), compared against the **in-repo closed-form analytical strip-theory approximation** (`stf_6dof_oblique_rao` in `scripts/run_seakeeping_waves.py`):

| Hull, Heading $\beta$ & Settled Duration | Surge RAO (VOF / STF) | Sway RAO (VOF / STF) | Heave RAO (VOF / STF) | Roll RAO (VOF / STF) | Pitch RAO (VOF / STF) | Yaw RAO (VOF / STF) | Mean Wave Drift $(\Delta\overline{F}_x,\; \Delta\overline{F}_y)$ *(unsettled, not gated)* |
|---|---|---|---|---|---|---|---|
| **Wigley IV · $\beta = 180^\circ$ Head** ($\text{Fr} = 0.20$, `14.30 s / 12T`) | **`0.213`** / `0.247` | **`0.000`** / `0.000` | **`0.854`** / `0.801` | **`0.000`** / `0.000` | **`1.155`** / `0.958` | **`0.000`** / `0.000` | **`(+6.08 N, +0.00 N)`** |
| **Wigley IV · $\beta = 135^\circ$ Quartering** ($\text{Fr} = 0.20$, `26.50 s / 20T`) | **`0.311`** / `0.315` | **`0.272`** / `0.394` | **`0.970`** / `0.877` | **`2.341`** / `1.732` | **`0.809`** / `0.830` | **`0.321`** / `0.295` | **`(+4.20 N, +2.41 N)`** |
| **Wigley IV · $\beta = 90^\circ$ Beam** ($\text{Fr} = 0.00$, `36.37 s / 20T`) | **`0.001`** / `0.000` | **`1.324`** / `1.328` | **`1.075`** / `0.988` | **`2.615`** / `4.714` | **`0.001`** / `0.000` | **`0.001`** / `0.000` | **`(+0.01 N, +2.46 N)`** |
| **Flared V-Chine · $\beta = 90^\circ$ Beam** ($\text{Fr} = 0.00$, `20.00 s / 11T`) | **`0.002`** / `0.000` | **`1.291`** / `1.309` | **`1.063`** / `0.952` | **`1.544`** / `2.114` (**`-41.0%`**) | **`0.001`** / `0.000` | **`0.001`** / `0.000` | **`(-0.01 N, +2.04 N)`** |

- **Forward-Speed Munk Yaw-Stability Note**: Restoring sharp apertures and 2nd-order TVD stern pressure recovery restores the physical potential-flow Munk destabilizing yaw moment of a bare un-appended Wigley IV at $F_n = 0.20$ in $h = 0.55\text{ m}$ water (measured static-yaw slope $dM_z/d\psi \approx +135\text{ N}\cdot\text{m/rad}$ at both $\psi = -2^\circ$ and $-4^\circ$, `8–12 s` means with heave and pitch free, somewhat below slender-body inviscid theory $(m_{22}-m_{11})U_0^2 \approx 156\text{–}191\text{ N}\cdot\text{m/rad}$). The soft yaw spring $k_\psi = 1.25 I_{66} \omega_{\text{moor}}^2 = 139.5\text{ N}\cdot\text{m/rad}$ alone would leave almost no net yaw stiffness. With an earlier version of this scheme, whose slope was $+157.9\text{ N}\cdot\text{m/rad}$, the uncompensated `wigley_quartering_135` buckled to $\bar{\psi} = -12^\circ$ / $\overline{F}_y = +27.4\text{ N}$. Passing a Wigley-specific `k_munk = 135.0 N·m/rad` to `k_yaw` for forward-speed Wigley 6-DOF cases (default `0.0` for all other hulls and at $U_0 = 0$) restores the intended net yaw natural frequency $\omega_{\psi,\text{eff}} \approx 1.15\text{ rad/s} \ll \omega_e$, settling `wigley_quartering_135` in `20T` at $\bar{\psi} = -0.74^\circ$, $\bar{y} = +9.61\text{ mm}$, and $\Delta\overline{F}_y = +2.41\text{ N}$ while matching STF Surge/Pitch/Yaw RAOs within `1.2%–9.1%`.
- **Beam-Sea Roll Reduction & Exact Symmetry**: In beam seas ($\beta = 90^\circ$), the flared hard-chine V-hull cuts settled Roll RAO by **`-41.0%` (`2.615 → 1.544`)** while Sway RAO matches STF within `0.3%–1.3%`. In unlocked 6-DOF head waves ($\beta = 180^\circ$), exact `y`-mirror pairing holds Sway, Roll, Yaw, and $\Delta\overline{F}_y$ to **`0.000`**.

---

## 6. Locked-2-DOF (`dof_mask = 20`) Head-Wave Sweep & Calm-Water Drag Validation (Journée 1992 Wigley IV, $\text{Fr} = 0.20$)

### 6a. Calm-Water Drag vs. Journée (1992) Delft Towing-Tank EFD ($R_T = 5.30\text{ N}$)

Towed in calm water at $\text{Fr} = 0.20$ ($U_0 = 1.0850\text{ m/s}$, free heave + pitch, `dx = 5.0 cm`):

| Configuration | Grid & Dimensions | Window | Total $R_T$ (N) | vs. Journée EFD (`5.30 N`) | Squat / Trim | Lateral $F_y$ |
|---|---|---|---:|---:|---:|---:|
| **Journée (1992) EFD** | Delft Tank 1 (`W = 4.22 m, h = 2.50 m`) | Steady | **5.30 N** | **1.00×** | — | `0.0000 N` |
| Prior Brinkman + 1st-order upwind (`main`) | `basin164k` (`W = 3.20 m, h = 0.55 m`) | `2.5–3.5 s` | `14.223 N` | `2.68×` | `-7.18 mm / +0.173°` | — |
| **Current 5×5 Aperture + TVD (`basin164k`)** | `128×64×20` (`W = 3.20 m, h = 0.55 m`, shallow/narrow) | `8.0–12.0 s` | **`8.792 N`** | `1.66×` | `-7.68 mm / +0.090°` | **`+0.0000 N`** |
| **Current 5×5 Aperture + TVD (`--calm-delft`)** | `delft553k` (`160×96×36`, `W = 4.80 m, h = 1.40 m`) | **`7.5–15.0 s`** | **`6.021 ± 0.588 N`** | **`1.14×`** | `-4.34 mm / -0.006°` | **`+0.0000 N`** |

- **Reproducible Delft-scale config**: `python3 scripts/run_seakeeping_waves.py --calm-delft --delft-duration 15.0` runs `GRID_DELFT` (`160×96×36 = 552,960` cells, $W = 4.80\text{ m}$ total / $3.60\text{ m}$ unsponged interior, $h = 1.40\text{ m}$, $F_{nh} = 0.293$). One-second windowed $F_x$ means from `4` to `15 s` oscillate stably around `6.02 N` (`5.72, 6.57, 6.08, 5.93, 5.54, 6.21, 6.12, 5.90, 6.15, 6.08, 6.16 N`), giving a long-window `7.5–15.0 s` mean of **`6.021 ± 0.588 N`** (`1.14×` Journée's `5.30 N` at `dx = 5 cm`).
- **Friction & grid-resolution note**: For exact Wigley IV wetted surface area $S = 1.7785\text{ m}^2$ and $\nu = 1.0 \times 10^{-6}\text{ m}^2/\text{s}$ ($Re = 3.255 \times 10^6$), ITTC-57 friction is **`3.856 N`** (`3.954 N` at $15^\circ\text{C}$, $\nu = 1.139 \times 10^{-6}$). Our Spalding wall-law shear (`~3.6 N` at `dx = 5 cm`) sits `~6%` below ITTC-57, consistent with `skWallNormalArea`'s `±6%` discrete wetted-area sensitivity to sub-cell vertical offset at `dx = 5 cm`.

### 6b. Head-Wave Wavelength Sweep (`128 × 64 × 20` 4-Wall Basin, Motions Settled)

> **Reference caveat:** This sweep uses the **Journée (1992) Wigley Hull IV geometry**, compared against `stf_strip_theory_rao` in `scripts/run_seakeeping_waves.py` (an in-repo closed-form analytical Lewis-form / Gerritsma–Beukelman approximation). Only harmonic heave and pitch amplitudes are convergence-gated (`mean_forces_settled: false`).

Towed at $\text{Fr} = 0.20$ ($U_0 = 1.0850\text{ m/s}$, $M = 150.0\text{ kg}$, $I_{55} = 84.375\text{ kg}\cdot\text{m}^2$, $A_0 = 4.0\text{ cm}$, $\gamma = 1.0$, `8–12 s` calm reference $R_{\text{calm}} = 8.792\text{ N}$, squat `-7.68 mm`, trim `+0.090°`) in the `3.20 m`-wide 4-wall absorbing basin (`basin164k`, `basin_stokes_4wall`), run until heave and pitch settle within `2%` over 3 consecutive periods:

| Hull & Wavelength Ratio $\lambda / L$ | Encounter $\omega_e$ (rad/s) | Settled Time / Periods | Upstream Gauge $A_{\text{up}}$ (mm) | Heave RAO $\vert z_{3a}\vert/A_{\text{up}}$ (VOF vs. in-repo STF) | Pitch RAO $\vert\theta_a\vert/(k A_{\text{up}})$ (VOF vs. in-repo STF) | Added Drag $\Delta R_{AW}$ (N) *(unsettled)* | $\sigma_{AW}$ (VOF vs. in-repo STF) *(unsettled)* |
|---|---:|---:|---:|---|---|---:|---|
| **Wigley IV** · $\lambda/L = 0.75$ | `8.03` | `7.83 s / 10T` | `40.6` | `0.197` vs. `0.022` | `0.202` vs. `0.124` | `+5.64 N` | `2.91` vs. `0.98` |
| **Wigley IV** · $\lambda/L = 1.00$ *(Resonant $\sigma_{AW}$ peak)* | `6.37` | `7.89 s / 8T` | `40.8` | **`0.683`** vs. `0.729` (`-6.3%`) | **`0.870`** vs. `0.785` (`+10.8%`) | `+14.88 N` | `7.58` vs. `5.16` |
| **Wigley IV** · $\lambda/L = 1.25$ | `5.27` | `8.34 s / 7T` | `41.2` | **`0.858`** vs. `0.801` (`+7.1%`) | `1.146` vs. `0.958` (`+19.7%`) | `+7.34 N` | `3.66` vs. `2.11` |
| **Wigley IV** · $\lambda/L = 1.50$ | `4.49` | `9.80 s / 7T` | `41.4` | **`0.816`** vs. `0.810` (`+0.8%`) | **`1.072`** vs. `1.016` (`+5.6%`) | `+3.71 N` | `1.84` vs. `0.90` |
| **Wigley IV** · $\lambda/L = 2.00$ *(Long-wave contour)* | `3.45` | `10.94 s / 6T` | `41.1` | **`0.866`** vs. `0.844` (`+2.5%`) | **`0.988`** vs. `1.071` (`-7.7%`) | `+2.01 N` | `1.01` vs. `0.28` |
| **Flared V-Chine (`chine=0.75`, $B=0.7385\text{ m}$)** · $\lambda/L = 1.25$ | `5.27` | `8.34 s / 7T` | `41.2` | `0.794` vs. `0.692` (`+14.7%`) | `0.969` vs. `0.815` (`+18.9%`) | `+8.08 N` | `2.67` vs. `1.38` |

### Issue #76 Root-Cause Diagnosis & Honest Engineering Trade-Offs
- **Why the Old Narrow-Channel (`head102k`, `W = 1.60 m`) Sweep Overshot `2.2×` at $\lambda/L = 1.00$**:
  1. **Primary cause (~75% of excess): transverse tank-wall standing-wave resonance.** The old `160 × 32 × 20` channel had width $W = 1.60\text{ m}$ (`2.67 B`) with unabsorbed periodic/slip sides ($k_y = 2\pi / W \implies \omega_{\text{tank},1} = 6.13\text{ rad/s}$ at $h = 0.55\text{ m}$, right beside $\omega_e = 6.37\text{ rad/s}$). Switching to the `3.20 m`-wide 4-wall absorbing basin (`basin164k`) damps that mode cleanly.
  2. **Secondary cause (~25% of excess): acceleration low-pass filter (`γ = 0.45`).** Setting default `γ = 1.0` removes the artificial negative damping bias cleanly with zero stability or clamp regressions.
- **Remaining Numerical Uncertainty**:
  - **Lower artificial damping near pitch/heave resonance ($\lambda/L = 1.25$)**: Removing smeared Brinkman damping sharpens resonant pitch response at $\lambda/L = 1.25$ (`0.858 / 1.146` vs. STF `0.801 / 0.958`, and `0.794 / 0.969` for flared chine), while $\lambda/L = 1.00, 1.50, 2.00$ match STF within `0.8%–10.8%` and all added-resistance rows are positive (resolving the prior negative `-0.80 N` at $\lambda/L = 2.00$ caused by the unsettled `3.5 s` calm tare).
  - **Coarse draft & short waves**: At $\lambda/L = 0.75$ ($T/\Delta x = 3.75$ cells), bow diffraction still yields `0.197` vs. `0.022` heave.
  - **Mean wave-drift forces not gated**: The calm-water tare averages `8–12 s` (`8.792 N`, 1-s means `8.58, 9.03, 8.72, 8.84 N`, `last4_span = 5.02% > 2.0%` so `calm_water_reference["settled"] = false`), and per-period mean horizontal wave forces are not convergence-gated.

## 7. Long-Crested JONSWAP Irregular Head Seas (`128 × 64 × 20` 4-Wall Basin, Fr = 0.20, `γ = 1.0`)

The wave-maker kernels (`sk1b`, `sk2`, `sk3`, `sk4`, `sk5`) take an extra `sea: SkSea = (enable, Arr[SkWaveComp, 32])`
argument: up to 32 linear finite-depth Airy components `((amp, (kx, ky)), (omega0, phase))` superposed on the primary
2nd-order Stokes wave, stretched by the total free surface. The 32-component sum runs only in wave-maker cells
(`if (spIn > 0)` compiles to a real branch), and each kernel evaluates only what it consumes (`stokesWaveAlpha` for
`sk1b`, `stokesWaveVel` for `sk2`/`sk5`, `stokesWavePrgh` for `sk3`/`sk4`). With `enable = 0` every kernel output is
bit-identical to the regular-wave pipeline (`problems.json` test B of each wave kernel is unchanged; test A drives a random 32-component directional sea).
The block is appended after `cfg`, so the host tail grows from 34 to 195 floats with all existing offsets unchanged; the
C99/Metal hosts advance `phase_i = omega_e,i t + eps_i` with `omega_e,i = omega0_i + kx_i u_inf`. Active directional
JONSWAP spectrum synthesis lives in [`crates/lam-hullwave/src/roll_damping.rs`](../crates/lam-hullwave/src/roll_damping.rs)
and [`crates/lam-seakeeping/src/wave_tank.rs`](../crates/lam-seakeeping/src/wave_tank.rs) (packed into `SkSea` in
[`crates/lam-seakeeping/src/tank_common.rs`](../crates/lam-seakeeping/src/tank_common.rs)); the historical campaign
results live in [`irregular_results.json`](irregular_results.json).
Both `--tank head` and `--tank basin` run in the wide `128 × 64 × 20` (`3.20 m`) 4-wall absorbing basin (`basin164k` /
`basin_stokes_4wall`) and inherit unfiltered acceleration `γ = 1.0` (`--acc-filter-gamma` override), eliminating the
`1.60 m` narrow-channel transverse sloshing resonance and artificial acceleration-filter bias (Issue #79).

**Sea:** JONSWAP Hs = 6.0 cm, Tp = 1.45 s (λp/L ≈ 1.05), γ = 3.3, 32 random-phase frequency-jittered components over
ω0 ∈ [0.65, 2.6] ωp (discrete Hs = 5.97 cm), 60 s records (12,000 steps), first 6 s discarded.
Apple M4 Max: **3.83 ms/step** (wave-only, `45.9 s` GPU) / **3.95 ms/step** (with hull, `47.4 s` GPU) on the 17-float
TVD/5×5-aperture `basin164k` pipeline.

- **C99 vs. Metal parity (10 steps, irregular sea + free heave/pitch, `γ = 1.0`):** max |Δ(α, χ, u)| = `3.31e-6`,
  max |Δp_rgh| = `2.43e-3 Pa`, all 6 rigid-body DOFs agree to `0.00e+00`, and host-advanced tail phases match
  ω_e t + ε to `4.43e-7 rad`.
- **Wave-only basin vs. analytic linear superposition** (deterministic sea, same points and times):

| Probe | Hs measured | Hs analytic | Ratio | Correlation | Lag | Encounter peak ω_e (meas / analytic) |
|---|---:|---:|---:|---:|---:|---:|
| Upstream (x = −1.975 m) | 5.80 cm | 5.90 cm | **0.983** | **0.994** | 0 ms | 6.68 / 6.68 rad/s |
| Midship lateral (x = +0.025 m) | 5.69 cm | 5.89 cm | **0.966** | 0.931 | −10 ms | 6.28 / 6.28 rad/s |

- **Wigley IV free heave + pitch in the same sea (`γ = 1.0`, `0` clamp hits):** σ_heave = **7.38 mm** (linear STF ×
  target spectrum: 7.22 mm; × per-frequency measured midship sea: 7.18 mm, **`+2.8%`**), σ_pitch = **1.156°** (STF ×
  target spectrum: 0.961°; × per-frequency measured midship sea: 0.953°, **`+21.3%`**). H1 cross-spectral RAOs
  (coherence `0.97–0.99` across the energy peak) track the wide-basin regular-wave sweep in §6 closely:
  - λ/L = 1.30: heave `0.868` (STF `0.802`), pitch `1.166` (STF `0.972`)
  - λ/L = 1.19: heave `0.883` (STF `0.799`), pitch `1.190` (STF `0.937`)
  - λ/L = 1.02: heave `0.678` (STF `0.749`, regular §6 `0.683`), pitch `1.007` (STF `0.811`)
  - λ/L = 0.77: heave `0.337` (STF `0.058`), pitch `0.301` (STF `0.164`)

### Limitations
- **Linear superposition only:** no 2nd-order bound sum/difference waves (set-down, bound long waves), so keep
  Hs/λp to a few percent. The primary 2nd-order Stokes wave remains available for regular-wave runs.
- **Short-wave numerical decay:** with 2nd-order TVD momentum and 5×5 apertures, midship incident Hs rises to **96.6%**
  of target (within the `5%` `S1` irregular-sea target), though the shortest components (λ ≈ 0.5 m ≈ 10 cells) still
  attenuate along the basin. Report responses against measured incident waves (as the H1 estimate does).
- **32 components max:** `SkSea` has a fixed `Arr[_, 32]`. Short-crested (directional) seas use the same kernels with
  spread `(kx, ky)` but need longer records or seed ensembles for converged directional statistics.

## 8. Short-Crested Irregular Seas in the 4-Wall Basin (`128 × 64 × 20`, `basin_stokes_4wall`, `γ = 1.0`)

Historical campaign record (originally run with the retired `scripts/run_seakeeping_irregular.py --tank basin`) →
[`irregular_basin_results.json`](irregular_basin_results.json).
Same JONSWAP sea and seed as §7 (Hs 6 cm, Tp 1.45 s, γ 3.3, Fr 0.20, 60 s records, first 6 s discarded, `γ = 1.0`,
12 s calm-water surge tare `R_calm_fx = 8.804 N`, Wigley forward-speed Munk yaw compensation `k_munk = 135.0 N·m/rad`,
`0` clamp hits). Short-crested seas use cos-2s spreading D(θ) ∝ cos^(2s)(θ/2) with s = 8 by **single summation** (each
of the 32 frequency components gets its own direction, stratified-sampled from D): component headings 135° ± 27.6°
(73°–191°). Directions are drawn after the frequencies, amplitudes and phases, so `long_135` and `short_135` share the
exact same (ω_i, a_i, ε_i) realisation and differ only in heading (a paired A/B comparison of spreading). All four
relaxation edges impose the full analytic sum, so components enter from whichever sides they come from. Apple M4 Max:
**3.73–3.88 ms/step** (`44.8–46.5 s` GPU per 60 s run).

- **C99 vs. Metal parity (10 steps, short-crested, full 6-DOF + mooring, `γ = 1.0`):** max |Δ(α, χ, u)| = `1.84e-6`,
  max |Δp_rgh| = `2.78e-3 Pa`, tail phase err `3.21e-7 rad`; all six rigid-body DOFs agree to `0.00e+00`.
- **Wave-only basin vs. analytic superposition** (each sea has its own wave-only run; all midship Hs ratios within `5%`):

| Sea | Probe | Hs ratio (meas / analytic) | Correlation | Lag |
|---|---|---:|---:|---:|
| Long-crested β = 180° | upstream (x = −1.975 m) | **0.983** | **0.994** | 0 ms |
| Long-crested β = 180° | midship (x = +0.025 m) | **0.966** | 0.931 | −10 ms |
| Long-crested β = 135° | upstream | **0.991** | **0.992** | 0 ms |
| Long-crested β = 135° | midship | **0.957** | **0.980** | −10 ms |
| Short-crested β = 135°, s = 8 | upstream | **0.986** | **0.995** | 0 ms |
| Short-crested β = 135°, s = 8 | midship | **0.963** | **0.987** | −5 ms |

- **Wigley IV, full 6-DOF on the soft horizontal mooring (ω_moor = 1.15 rad/s, `k_munk = 135.0 N·m/rad`, `γ = 1.0`), β = 135°.**
  CFD σ split into wave-frequency response and slow drift at midway between ω_moor and the lowest component encounter
  frequency (2.60 rad/s long-crested, 2.34 rad/s short-crested; recorded in the JSON). Linear 6-DOF STF is summed over
  components at their own headings and scaled by that sea's own two-probe incident-wave ratio (0.974 long-crested,
  0.975 short-crested):

| Mode | Long-crested: CFD σ (wave-freq) | STF | Short-crested: CFD σ (wave-freq) | STF | Slow-drift share (long / short) |
|---|---:|---:|---:|---:|---:|
| Surge | 6.63 (**1.92**) mm | 2.35 | 5.51 (**3.48**) mm | 2.93 | 92% / 60% |
| Sway | 7.48 (**2.43**) mm | 3.03 | 8.12 (**6.44**) mm | 10.99 | 89% / 37% |
| Heave | **11.75** mm | 10.52 | **12.50** mm | 9.89 | 0% |
| Roll | **1.65°** | 1.25° | **2.23°** | 4.37° | 0% |
| Pitch | **1.38°** | 1.13° | **1.18°** | 0.96° | 0% |
| Yaw | 0.50 (**0.31**)° | 0.36° | 0.57 (**0.36**)° | 0.53° | 61% / 61% |

**Reading the table**
- With the 5×5 aperture + TVD solver and unfiltered `γ = 1.0`, wave-frequency heave (`+12%` long / `+26%` short) and
  pitch (`+22%` long / `+23%` short) sit higher than linear STF (consistent with the sharpened resonant pitch/heave
  response seen in the regular-wave sweep §5–§6 after removing smeared Brinkman damping).
- Long-crested roll is ~31% above STF (closer to STF than the prior `γ = 0.38` Brinkman run's `+58%`), and yaw matches
  wave-frequency STF within `-15%` with `k_munk = 135.0 N·m/rad`.
- **Short-crested roll is dominated by two components.** 93% of the short-crested STF roll variance comes from the
  peak-energy component (ω0 = 4.23 rad/s) landing at β = 73° and another (ω0 = 4.80 rad/s) at β = 94°, both near roll
  resonance (ω_e ≈ 3.5–5.0 rad/s, linear RAO ≈ 4). The CFD responds at about half of that (2.23° vs. 4.37°), consistent with
  the viscous/nonlinear roll damping that linear STF lacks near resonance.
- Surge, sway and yaw on the soft mooring contain a large **slow-drift** part, a 2nd-order difference-frequency response
  near ω_moor that linear STF cannot contain. Wave-frequency parts agree within `15–20%` (surge, sway, yaw) for the
  long-crested sea; short-crested wave-frequency surge/sway/yaw differ from STF by +19% / −41% / −33%, again dominated by
  the few near-beam components.

### Limitations
- 32 components spread over both frequency and direction gives coarse directional statistics: one or two near-beam
  components near roll resonance can set the whole short-crested roll/sway/yaw σ. Longer records, more components or an
  ensemble of seeds are needed for converged short-crested σ.
- The basin interior is only ~4.8 × 2.0 m (1.6 L × 0.7 L), and the 0.6–0.8 m relaxation frames are thinner than the longest
  components (λ up to ~4.5 m), so long-wave absorption of the hull's radiated waves is imperfect.

---

## 9. Differentiable Finite-Re FSI Evolution (`@grad sk_evolve_two_level_fsi_f64` in `seakeeping_fsi_grad.lay`)

Split into dedicated `lam_seakeeping/seakeeping_fsi_grad.lay` (PR #195; `5` entrypoints: `sk_evolve_two_level_fsi_{f64,f32}`, `sk_step_two_level_6dof_f64`, `sk_evolve_two_level_6dof_{f64,f32}`, also exposed via native Rust `lamx` op `seakeeping.fsi_opt` in PR #257), preserving full reverse-mode `@grad` differentiability through `Solver.evolve` + `Solver.pcg` + two-level `SDFBrick` `scatterAdd` AD:

- **Discrete Physics**:
  1. **Nonlinear Smooth-Upwind Advection & $C^\infty$ Algebraic VOF Interface Compression (`stdlib.cutcell.{cutAdvectUpwind,cutVofNormal,cutVofAdvectCompressStep}`)**: $C^\infty$-smooth velocity split $u^\pm = \tfrac{1}{2}(u \pm \sqrt{u^2 + \epsilon_u^2})$ ($\epsilon_u = 10^{-6}$) for both $(\mathbf{u}\cdot\nabla)\mathbf{u}$ momentum and VOF $\alpha$ transport, paired with a toggleable (`SkCutPhysCfg.cAlphaSmooth`) conservative donor–acceptor Weller / Olsson–Kreiss compressive flux $F_{L\to R} = c_\alpha \big(v_c^+ p_+(\alpha_L) p_+(1-\alpha_R) + v_c^- p_+(\alpha_R) p_+(1-\alpha_L)\big)$ weighted by symmetric cut-cell face apertures `ap` — preserves uniform fields identically, stays strictly bounded in $[0, 1]$ without hard clamping, recovers pure smooth-upwind identically when `cAlphaSmooth == 0.0`, and sharpens free surfaces at `1000:1` density ratio while conserving water volume.
  2. **Strictly SPD Variable-Density `p_rgh` Pressure-Poisson Projection (`Solver.pcg` + `stdlib.cutcell` Exact-Galerkin MG V-Cycle)**: Solves the Brinkman-consistent piezometric pressure equation ($p_{\text{rgh}} = p + \rho g (z - z_{\text{ref}})$) via `cutPoissonApply` preconditioned by a matrix-free 4-level Exact-Galerkin Geometric Multigrid V-Cycle (`cutMgVcycle4`, `tol = 1e-10` in F64 and `tol = 5e-7` in F32), preserving `Solver.pcg`'s single-solve IFT `@grad` adjoint while achieving matched face-mobility velocity correction for unconditional `1000:1` water-air and cut-cell stability at any still-water elevation $z_{\text{ref}}$. On the forward packed solver track, `sk4_prgh_poisson_pcg` pairs `cutPoissonApplyPeriodic` with the 4-level `cutMgVcycle4` preconditioner (`tol = 5e-7`), converging a `64×16×16` `833:1` cut-cell Wigley tank to **`4.20 × 10⁻⁷ <= 1e-6`** (`V1` residual gate) in `16` PCG iterations (vs. `3.69 × 10⁻¹` under 18 fixed Heavy-Ball Jacobi sweeps).
  3. **Decoupled `(bcTag, spongeW)` Contract & Smooth Wave Relaxation**: Discrete topology tags `bcTag: Buf[I32, N]` (`BcFluid = 0`, `BcWall = 1`, `BcAtmosphere = 2`, `BcOpenOutlet = 3`, `BcDirichletInlet = 4`) are decoupled from continuous signed relaxation weights `spongeW: Buf[F64, N]` (`smooth5(spongeW)` for incident 2nd-order directional Stokes + `reduce2d`-superposed linear Airy `seaComps` wave-makers; `smooth5(-spongeW)` for calm absorbing beaches, $C^2$-smooth at `0` and `±1` with in-loop phase advancement `t += dt`).
- **Verification & Physics Benchmarks (`scripts/validate_seakeeping_fsi.py`)**:
  - **Multi-Backend Parity**: `5/5` PASS `[vm]` and `[all]` in `lam_seakeeping/seakeeping_fsi_grad.lay` (alongside `32/32` in `seakeeping.lay` and `4/4` in `seakeeping_strip.lay`: VM + C99 + `c-emu` `df64` + Apple Metal GPU), plus clean `lam compile -target swift` Swift 6 Metal bindings.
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

## 10. In-Kernel 6-DOF Rigid-Body FSI Inside `Solver.evolve` (`sk_step_two_level_6dof_f64`, `@grad sk_evolve_two_level_6dof_f64` in `seakeeping_fsi_grad.lay`)

Completes the Issue #22 unification of forward and differentiable two-phase cut-cell CFD by moving the full 6-DOF quaternion rigid-body integrator (`stdlib/rigid6dof.{lam,lay}`) and live moving-hull FSI coupling inside `Solver.evolve`:

- **Pure `.lam`/`.lay` Semi-Implicit 6-DOF Rigid-Body Integrator (`stdlib/rigid6dof.{lam,lay}`)**:
  - Semi-implicit Euler principal-axis quaternion Newton–Euler equations (`vNew = v + a*dt; pRaw = p + vNew*dt`; `wbNew = wb + alpha*dt; dq = exp(wbNew*dt)`; symplectic for translation and single-axis rotation) with explicit gravitational weight `-mass * gravity`, non-silent translational position-limit hit accounting (`limitHits: I32` in `Rigid6State` and `SkCut6DofOut`), reference-anchored `cgRef` displacement clamping and soft horizontal mooring springs (`omegaMoor`, exact `sqrt`-free damping `2*0.42*1.25*mass*omegaMoor` for $C^\infty$ `@grad`), 4th-order Taylor SO(3) exponential map (`quatExpBody`, exact at `th2 <= 1e-16`), locked-axis zero-mass/inertia denominator guards, and per-DOF bitmask locking (`dofMask`: bits `1,2,4` = world `x,y,z`; bits `8,16,32` = body `roll,pitch,yaw`).
  - **Integrator Dynamics & Weak-Coupling Trade-Off**: At `gammaRelax = 1.0`, semi-implicit Euler is symplectic for translation and single-axis rotation with exact zero first-order numerical damping on undamped harmonic oscillators (`zeta = 0`, verified in `std19_rigid6dof`, eliminating the `-0.25 * omega * dt` growth of explicit trapezoidal updates; torque-free 3-axis asymmetric-body rotation retains $O(\Delta t)$ secular energy/angular-momentum drift from the explicit gyroscopic term while unit-quaternion norm is held to `1e-16`). Under weak (explicit, non-sub-iterated) FSI coupling, bodies whose added mass $A_{33} \approx M$ require `gammaRelax < 2/(1 + A_{33}/M)` for heave stability, which introduces first-order negative damping bias `zeta_bias = -0.5 * omega * dt * (1 - gammaRelax) / gammaRelax` (reported explicitly alongside measured damping).
- **Coupled Moving-Hull Cut-Cell FSI (`sk_step_two_level_6dof_f64` & `@grad sk_evolve_two_level_6dof_f64`)**:
  - Re-evaluates hybrid `TwoLevelBrick` + analytic 3D H105 hydrofoil `chi`, advective-form upwind VOF advection (`a_f * u * (q_i - q_nbr)`) + $C^\infty$ interface compression (no solid-cell `chi^2` `alpha` blending; exterior water conservation is measured empirically via `sum(fm * (1 - chi(pose)) * alpha)` rather than structurally exact by flux divergence), interior-only moving-hull Brinkman velocity penalization (`chiIn = smooth5(2*chi - 1)`, zero for `chi <= 0.5` like `seakeeping.lam`) toward `u_b = v_cg + omega x (x - cg)`, moving-hull piston face fluxes `cutPrghRhsMoving` (`(nw_i*nw_j - apP_f) * 0.5*(u_b,i + u_b,j)`), 3-level Exact-Galerkin MG-PCG pressure projection, and one unified momentum-consistent Gauss–Green + interior Angot/Brinkman 6-wrench integral `fm * (p_tot * grad(chi) * dV + mu * |grad(chi)| * (dV/dx) * (u - u_b) + chiIn * rho * dV * (gammaBrink * (u - u_b) + (u - uPrev)/dt))` across `sk_evolve_two_level_fsi_f64`, fixed-pose (`dofMask == 0`), and free-motion (`dofMask != 0`) modes.
- **Verification & Physics Benchmarks (`stdlib/tests.lay` + `scripts/validate_seakeeping_6dof.py` + `validation/baselines.json`)**:
  - **Stdlib & Multi-Backend Parity**: `std19_rigid6dof` passes `4/4 [all]` and G4 `@grad` (`51` coords, `med_rel = 2.92e-12`, `max_rel = 1.29e-08`); all 5 kernels in `seakeeping_fsi_grad.lay` pass `lam check -backend all` (VM + C99 + `c-emu` `df64` + Apple Metal GPU, `tol = 1e-10`), `check_all.py` passes all `28/28` suites (`29` active Bazel `lam_corpus` targets), and `lam compile -target swift` typechecks cleanly under Swift 6.
  - **Exhaustive G4 `@grad` AD**: **`846/846` coordinates PASS** on `sk_evolve_two_level_6dof_f64.vjp` (`med_rel = 0.00e+00`, `max_rel = 1.75e-07` vs `1e-4` G4 gate) across `(pts, spongeW, alpha0, vel0, p0, rigid0, dx, dt, phys, wave, seaComps, rigidCfg, pool, coarse, brickGeom, pivot, demiOff, foils, epsSdf)` with `dofMask = 63`, explicit `gravity`, active `cAlphaSmooth = 0.75`, active Stokes+irregular sea, and active H105 hydrofoils.
  - **Cross-Kernel Unified Force, Offset-CG, Zero-Denom, Gravity & `limitHits` (`Test 1`)**: `sk_evolve_two_level_fsi_f64` vs `sk_step_two_level_6dof_f64` (`dofMask = 0` and `dofMask = 32`) stationary drag `F_x = 59.190485 N` (`|fsi - m0| = 0.000e+00`, `|m0 - m32| = 2.842e-14`, `pose_drift = 0.000e+00`), offset world `CG = (2.15, -1.50)` locked-axis drift `0.000e+00`, zero mass/inertia on locked axes `fault_bits = 0x0`, explicit `-m*g` draft sensitivity (`z(120 kg) = +0.0090 m` vs `z(240 kg) = -0.0028 m`), and non-silent `limitHits = 3` on a `2 mm` heave clamp.
  - **Tank contact (`wallHits`)**: counts the steps on which the hull touches a tank wall or the floor, or comes within half a cell of one. `sk_step_two_level_6dof_f64` returns the same flag for each step. Forces from such a run are not open-water forces, so use a larger tank. `crates/lam-seakeeping/tests/seakeeping_physics_tests.rs` checks a hull clear of the tank, on the floor and through each side wall, and verifies `check_wall_clearance` / `check_tank_size` in `crates/lam-seakeeping/src/tank_common.rs`.
  - **Step-vs-Evolve Equivalence (`Test 2`, `dofMask = 63`)**: Host-looped `sk_step_two_level_6dof_f64` matches `sk_evolve_two_level_6dof_f64` to `cg_diff = 0.00e+00`, `rpy_diff = 1.39e-17`, `meanF_diff = 2.27e-13`, `limitHits = 0/0`.
  - **Journée (1992) Wigley IV Calm-Water Free Roll Decay & Exterior Water Conservation (`Test 3`, `phi0 = 10°`, `dofMask = 12`, `dx = 0.08 m`, `dt = 0.008 s`, `gammaRelax = 0.85`, `gammaBrink = 400`, `450` steps)**: Closed-tank physical water volume outside the hull (`sum(fm * (1 - chi(pose)) * alpha)`) holds to **`|ΔV_ext/V0| = 3.70 × 10⁻⁵`** (`dofMask = 32`, `200` steps), **`5.68 × 10⁻⁵`** (`dofMask = 12` roll decay, `450` steps; `limitHits = 0`, `max|heave| = 0.07 cm`), and **`7.16 × 10⁻⁴ <= 10⁻³`** over a full cell of forced vertical heave descent (`100` steps, `z = -0.080 m`, where raw `sum(fm * alpha)` shifts by `2.35%` from swept hull volume); restoring moment `M_x(10°) = -20.78 N·m` (analytic `-24.21 N·m`, `14.2% <= 20%`); damped roll extrema `-7.36° → +5.84° → -4.08° → +3.26°`, natural period **`T_d = 1.632 s`** (analytic `1.503 s`, `8.6% <= 15%`), measured damping **`zeta = 0.0736`** (semi-implicit integrator bias `-0.0027`, inferred fluid damping **`zeta_fluid = 0.0764`**).
  - **Coarse-Grid Wave Response Smoke Test (`Test 4`, Wigley IV `30×14×12`, `dx = 0.22 m`, `420` steps = `6.30 s`, post-`2.55 s` detrended harmonic projection, `gammaRelax = 0.75`, `limitHits = 0`)**: Smoke test verifying wave-driven motion clearly above the calm control (in-repo linear STF strip-theory fit values printed for fine-grid context, not as coarse-grid tolerances): calm control `heave_RAO_ctrl = 0.0219`, `pitch_RAO_ctrl = 0.0184`; head-sea (`180°`) `heave_RAO = 0.381` (**`17.4×` calm**; in-repo STF fit `0.801`), `pitch_RAO = 0.424` (**`23.1×` calm**; in-repo STF fit `0.958`), `max|heave| = 7.76 cm < 14 cm`, diagnostic coarse-grid `dFx = +15.67 N` (`88.48` vs `72.81 N`); oblique-sea (`135°`, 6-DOF moored) `roll_amp = 2.692°` (in-repo STF fit `10.02°`), `heave_RAO = 0.172 > 0.04` (in-repo STF fit `0.877`), bounded `max|surge| = 0.345 m`, `max|sway| = 0.206 m`, `max|heave| = 0.066 m`.
  - **Irregular Directional JONSWAP / Buoy-Spectrum 6-DOF Wave Response (`Test 5`, `seaEnable = 1`, `K = 32`, `420` steps, `limitHits = 0`)**: Historical directional buoy-spectrum JONSWAP fitting check (originally run via the retired `scripts/irregular_sea.py` against a 46-bin ocean buoy spectrum, `R² = 0.99999`; active directional JONSWAP synthesis lives in `crates/lam-hullwave/src/roll_damping.rs` and `crates/lam-seakeeping/src/wave_tank.rs`), verifying exact step-vs-evolve parity (`cg_diff = 0.00e+00`) and 420 moored 6-DOF steps (`sigma_heave = 0.57 cm` [`3.0×` calm], `sigma_roll = 2.74°`, `sigma_pitch = 0.33°` [`2.9×` calm], `max|heave| = 6.7 cm`).
- **Coupled 6-DOF Wave Seakeeping & H105 Stabilizer Foil `@grad` Optimization (`scripts/optimize_hull_fsi.py --demo seakeeping`)**:
  - Uses a positively stable widened hull (`L = 2.0 m, B = 0.72 m, T = 0.20 m, piv_z = -0.32 m`, verified calm `5.0° → +2.04°` righting in `0.5 s`), explicit `gravity = 9.81`, upright initial release (`roll0 = 0°`), `55`-step (`1.10 s`) pre-initialized wave rollout (line search rejects and halves step on any `limitHits > 0` or kernel fault), and zero-wave calm control (`RMS roll = 0.000°` calm vs `3.30°` regular / `2.16°` JONSWAP wave). *(Note: `1.10 s` is a compact optimization-horizon rollout demonstrating live end-to-end 6-DOF VJP descent rather than a stationary multi-minute sea-state average.)*
  - **Regular Oblique Waves (`20×12×10`, `55` steps, `beta = 135°`)**: C99 primal **`244 ms`**, full 6-DOF reverse-mode VJP **`2,253 ms`** (`9.25×` primal), matching central FD to **`1.40e-10 .. 3.58e-09`** across all 5 design variables (`twist_deg`, `chord_m`, `camber`, `mount_x`, `trim_deg`) and top active 3D `SDFBrick` `pool` coefficient (`1.40e-10`), cutting `J` by **`-13.0%`** (`78.40 → 68.19`, RMS heave `3.33 → 2.94 cm`, RMS roll `3.30° → 2.89°`, RMS pitch `5.92° → 5.65°`).
  - **Short-Crested JONSWAP & Buoy-Spectrum Mode (`--jonswap` / `--buoy-spec`, `K = 24` directional `cos-2s` `s = 8.0` × `2` random-phase seeds, 4-wall relaxation perimeter)**: Multi-seed averaged `@grad` VJP matches central FD to **`1.16e-10 .. 7.44e-09`** across all 5 foil/trim parameters + `SDFBrick` `pool` (`1.16e-10`), cutting coupled 6-DOF seakeeping objective `J` by **`-23.6%`** (`37.32 → 28.53`, RMS roll `2.16° → 1.75°`, RMS pitch `4.08° → 3.47°`, RMS heave `1.34 → 1.19 cm`).

---

## 11. Chunked Forward 6-DOF Craft Kernel with Per-Step Motion Traces (`sk_evolve_craft_6dof_trace_f32`, Issue #215)

Forward-only chunked `f32` kernel in `lam_seakeeping/seakeeping.lay` that runs arbitrary `steps`-step chunks of coupled 6-DOF craft seakeeping inside a single `.lamp` / Metal / C99 invocation, eliminating the need to compile a custom native host binary for irregular-sea studies.

### Physics & State Handoff
- **Per-step pipeline:** `sk0SdfTwoLevelCraftPass` (two-level SDF brick hull + up to 4 analytic H105 foils) $\to$ `sk2MomSaPass` (`useSst == 0`) or `sk2MomSstPass` (`useSst != 0`, persistent `(k, omega)` buffer `kw`) $\to$ `sk3PrghRhsPass` $\to$ `sk4PrghMgPass` (`nPoisson <= 0`, sync-free 5-level Exact-Galerkin MG via `s1..s4`) or `nPoisson` sweeps of `sk4PrghPoissonPass` (`nPoisson > 0`, Heavy-Ball Jacobi parity mode) $\to$ `sk5VofVelStepPass` $\to$ fused `sk6ForcesMomentsProbesAndWalls` (6-DOF wrench + 2 surface-elevation probes + tank-wall proximity check) $\to$ `stdlib.rigid6dof.rigid6Step` (with optional Munk yaw stiffness `kMunk`).
- **In-kernel wave advancement & chunking invariance:** Pass the unmodified base `cfg` (target primary amplitude and `t = 0` phase) and unmodified base `sea` (32 irregular components with un-ramped amplitudes and `t = 0` phases) on every chunk. Each step advances `tNext = tStep + dt`, applies the cosine start-up ramp (`tRamp`), wraps encounter phases `(omega0 + kx * uInf) * tStep` via three-part Cody-Waite range reduction (`6.28125f`, `0.0019350052f`, `3.019916e-7f`, exact for `|q| <= 4096`) into `[0, 2*pi)`, and unlocks rigid-body motion once `tStep + 0.5*dt >= tFree` (when `tFree >= 0`; pass `tFree < 0` to keep the craft restrained for the full chunk regardless of `dofMask`). Passing `(gridOut, kwOut, rigOut, tOut)` directly into the next chunk produces bit-identical (`0.000e+00`) results to running all steps in one call. Note: repeated `f32` `tNext = tStep + dt` accumulation over multi-minute runs (`~15,000` steps) with non-dyadic `dt` (e.g. `0.004 s`) can accumulate `~10 ms` of float32 rounding drift; choose a binary-exact `dt` (such as `1/256 s = 0.00390625 s`) for zero drift over long horizons.
- **Inputs & Outputs:**
  - `evolveCfg: SkEvolveCfg(tRamp, tFree, kMunk, useSst, nPoisson, probe0XY, probe1XY)` — `kMunk` applies `-kMunk * yaw` only when both `kMunk > 0` and `rigidCfg.omegaMoor > 0`; probe coordinates outside `[0, nx) × [0, ny)` (e.g. `(-1, -1)`) disable that probe and return `0.0`.
  - `s1..s4`: MG coarse-level scratch buffers sized by `N_k = nx_k * ny_k * nz_k` with `n_{k+1} = max(1, (n_k + 1) // 2)` for `k = 1..4` (matching `sk4_prgh_mg`).
  - `traceIn: Buf[F32, T]` (`T >= steps * 29`) sizes the flat output trace buffer.
  - Returns `(gridOut, kwOut, rigOut, tOut, wallHits, traceOut)` where `rigOut.limitHits` tracks cumulative translational limit hits and `wallHits` counts steps in the chunk where the craft came within `0.5 * dx` of a tank wall.

### Per-Step Trace Layout (`steps × 29` flat `f32`)

| Columns | Quantities | Units |
|---|---|---|
| `0` | `t` | s |
| `1..3` | `cg.x, cg.y, cg.z` | m |
| `4..6` | `roll, pitch, yaw` (ZYX Euler) | rad |
| `7..9` | `vel.x, vel.y, vel.z` | m/s |
| `10..12` | `omega.x, omega.y, omega.z` | rad/s |
| `13..15` | `accEff.x, accEff.y, accEff.z` | m/s² |
| `16..18` | `alphaBEff.x, alphaBEff.y, alphaBEff.z` | rad/s² |
| `19..21` | `fx, fy, fz` | N |
| `22..24` | `mx, my, mz` | N·m |
| `25..26` | `waterVol, mixKe` | m³, J |
| `27..28` | `etaP0, etaP1` | m |

### Worked Multi-Chunk Irregular-Sea Example
```python
# Initialize tank grid (17*N f32), kw (2*N f32, zeros for auto-init), two-level brick + 4 foils,
# base cfg (target waveAmp & t=0 phase), base 32-component JONSWAP sea, rig0, and rigidCfg.
evolve_cfg = (t_ramp, t_free, k_munk, use_sst=1, n_poisson=0, probe0_xy=(5, 5), probe1_xy=(12, 5))
t_cur = 0.0
traces = []
for chunk in range(n_chunks):
    grid, kw, rig, t_cur, wall_hits, trace_chunk = run_sk_evolve_craft_6dof_trace_f32(
        grid, kw, pool, slots, coarse, brick_dims, brick_geom, foils4, demi_off,
        dims, cfg_base, sea_base, rig, rigid_cfg, evolve_cfg, t_cur, chunk_steps,
        s1, s2, s3, s4, np.zeros(chunk_steps * 29, dtype=np.float32),
    )
    traces.append(trace_chunk.reshape(chunk_steps, 29))
full_trace = np.vstack(traces)  # bit-identical to running n_chunks * chunk_steps in one call
```
- **Verification (`scripts/test_seakeeping_chunked_trace.py`):**
  - Exact `0.000e+00` bit-for-bit chunking (`1 × 6` vs `3 × 2` chunks) on live Apple Metal GPU for both SA+Jacobi (`23.2 ms`) and Menter `k-ω SST` + 5-level MG (`31.1 ms`) with 32-component JONSWAP sea, start-up ramp, delayed `tFree` unlock, active H105 foil, mooring, and `kMunk`.
  - Direct live Metal GPU parity vs `make_fsi_host_metal_src(..., craft=True)`: `max_F_rel = 2.07e-7` (`max|deta| = 4.67e-7`) on restrained `dofMask = 0`, `max_F_rel = 4.33e-3` (`max|dz| = 0.17 mm`) on free heave+pitch `dofMask = 20`, and matching 6-DOF mooring + `kMunk` yaw stiffness (`dofMask = 63`); the small free-motion delta is expected because `stdlib.rigid6dof.rigid6Step` uses symplectic Euler (`p += dt * v_new`) whereas the legacy Metal host uses trapezoidal position/angle integration (`p += 0.5 * dt * (v + v_new)`).
  - Verified `wallHits` and `limitHits` accounting and `.lamp` plugin bundle export (`lam compile -target lamp`).
