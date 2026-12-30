# Laminate Physics — Capability Matrix (`lamx` Solver Modes)

**Legend:** `✓` validated / reliable · `≈` trends / uncalibrated · `◐` partial / restricted · `△` low absolute accuracy · `·` not supported

All solver modes run through one standalone CLI (**`lamx`**; see [CLI & Workflows](lamx.html)) over one shared geometry pipeline (watertight `.stl` meshes from `lamx cad` / `lamx hull` and format-v2 two-level `SDFBrick`s from `lamx sdf`). The eight active solver modes below progress cleanly across four fidelity tiers — from millisecond hydrostatics to full 3D two-phase viscous CFD. Supporting CAD/SDF libraries (`lam_cad`, `lam_sdf_brick`, `lam_sdf_foil`), passive VOF advection testbeds (`lam_vof`), and archived solvers under [`archive/`](../archive/README.md) are omitted from the matrix. All runtimes were measured on an **Apple M4 Max** (Metal GPU or 1-core `clang -O3` C99).

---

## Canonical Mode Map

| Tier | Canonical Mode | `lamx` Command(s) | Underlying `.lay` Corpus |
|---|---|---|---|
| **0 · Static** | **Hydrostatics** | `lamx hydro` | `lam_hydro/hydrostatics.lay` |
| **1 · Potential** | **Potential Flow — Hull Wave & 6-DOF** | `lamx hullwave` | `lam_hullwave/hullwave*.lay` |
| **1 · Potential (`@grad`)** | **Potential Flow — Differentiable Hull & Foil** | `lamx hullwave opt\|seakeeping`, `lamx foil` | `hullwave_grad*.lay`, `hullwave_vlm_grad.lay` |
| **1 · Potential (`@grad`)** | **Potential Flow — Propeller & Self-Propulsion** | `lamx prop`, `lamx self-prop` | `prop_vlm_grad.lay`, `self_propulsion.lay` |
| **1 · Strip (`@grad`)** | **Strip Theory & Roll Co-Design** | `lamx seakeeping rao\|irregular\|strip-opt\|roll-opt` | `seakeeping_strip.lay`, `hull_roll_opt.lay` |
| **2 · 1-Phase Viscous** | **Single-Phase LES** | `lamx les` | `lam_les/les.lay` |
| **3 · 2-Phase VOF** | **Two-Phase VOF — Fixed-Body & Foils** | `lamx interfoam` | `lam_interfoam/interfoam.lay` |
| **3 · 2-Phase VOF** | **Two-Phase VOF — 6-DOF Wave Basin** | `lamx seakeeping tank\|multifidelity` | `lam_seakeeping/seakeeping.lay` |

---

## 1. Geometry Input

| Mode (`lamx`) | Poly | Quad | Wake | Brick | Foil |
|---|:---:|:---:|:---:|:---:|:---:|
| **Hydrostatics** (`lamx hydro`) | ✓ | · | · | · | · |
| **Potential Flow — Hull Wave & 6-DOF** (`lamx hullwave`) | · | ✓ | ✓ | ✓ | · |
| **Potential Flow — Differentiable Hull & Foil** (`lamx hullwave opt\|seakeeping`, `foil`) | · | ✓ | ✓ | ✓ | · |
| **Potential Flow — Propeller & Self-Propulsion** (`lamx prop`, `self-prop`) | · | ✓ | ✓ | · | · |
| **Strip Theory & Roll Co-Design** (`lamx seakeeping rao\|irregular\|strip-opt\|roll-opt`) | ✓ | · | · | · | · |
| **Single-Phase LES** (`lamx les`) | · | · | · | ✓ | ✓ |
| **Two-Phase VOF — Fixed-Body & Foils** (`lamx interfoam`) | · | · | · | ✓ | ✓ |
| **Two-Phase VOF — 6-DOF Wave Basin** (`lamx seakeeping tank\|multifidelity`) | · | · | · | ✓ | ✓ |

- **Poly:** Closed outward triangle meshes (`MeshTri[F64]` + `SE(3)` `RigidPose[F64]` in `lamx hydro`) or 2D hull cross-section station tables (`StripStation` in `lamx seakeeping rao|irregular|strip-opt`).
- **Quad / Wake:** 3D body quad panels and trailing lifting-wake strips — vortex-lattice foil panels with circular-buffer or steady horseshoe wakes in `lamx hullwave` / `lamx foil`, and cyclic helical propeller blades in `lamx prop`. (`lamx hullwave` also accepts triangulated hull surfaces for waterline-clipped WLS quadrature.)
- **Brick / Foil:** Format-v2 two-level B-spline `SDFBrick`s (sparse fine + coarse; see [`sdf-brick.html`](sdf-brick.html)) and up to 4 analytic 3D H105 hydrofoils or struts. `lamx les` and `lamx interfoam` use these through their SDF cut-cell kernels; axis-aligned block masks remain for box tanks and dam breaks (`lamx interfoam dambreak`).

---

## 2. Degrees of Freedom (DOF) & Differentiability (`@grad`)

| Mode (`lamx`) | 0DOF | 1DOF | 2DOF | Heel | 6DOF | AD:Pos | AD:Shp |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Hydrostatics** (`lamx hydro`) | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ |
| **Potential Flow — Hull Wave & 6-DOF** (`lamx hullwave`) | ✓ | ✓ | ✓ | ✓ | ✓ | · | · |
| **Potential Flow — Differentiable Hull & Foil** (`lamx hullwave opt\|seakeeping`, `foil`) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| **Potential Flow — Propeller & Self-Propulsion** (`lamx prop`, `self-prop`) | ✓ | · | · | · | · | · | ✓ |
| **Strip Theory & Roll Co-Design** (`lamx seakeeping rao\|irregular\|strip-opt\|roll-opt`) | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ |
| **Single-Phase LES** (`lamx les`) | ✓ | · | · | · | · | · | · |
| **Two-Phase VOF — Fixed-Body & Foils** (`lamx interfoam`) | ✓ | · | · | · | · | · | · |
| **Two-Phase VOF — 6-DOF Wave Basin** (`lamx seakeeping tank\|multifidelity`) | ✓ | ✓ | ✓ | ✓ | ✓ | · | · |

- **1DOF / 2DOF / Heel:** Heave equilibrium, coupled heave + pitch running trim, and large-angle heel or free-roll decay sweeps.
- **6DOF:** `lamx hullwave` (forward and differentiable `hullwave.seakeeping` with Revolve `@grad`) solves coupled 6-DOF acceleration potential with implicit modal added mass. `lamx seakeeping rao|irregular` solves frequency-domain linear 6-DOF STF strip theory with `@grad` wrt station geometry. `lamx seakeeping tank|multifidelity` unlocks any 6-DOF subset via `dof_mask` with optional soft mooring.

---

## 3. Physical Regimes Allowed

| Mode (`lamx`) | V=0 | Calm | FS | Wake | Foil | 1-Ph | 2-Ph | RegW | IrrW | Turb |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Hydrostatics** (`lamx hydro`) | ✓ | · | ◐ | · | · | · | · | · | · | · |
| **Potential Flow — Hull Wave & 6-DOF** (`lamx hullwave`) | ✓ | ✓ | ◐ | ✓ | ✓ | · | · | ✓ | ✓ | · |
| **Potential Flow — Differentiable Hull & Foil** (`lamx hullwave opt\|seakeeping`, `foil`) | ✓ | ✓ | ◐ | ✓ | ✓ | · | · | ✓ | ✓ | · |
| **Potential Flow — Propeller & Self-Propulsion** (`lamx prop`, `self-prop`) | · | ✓ | · | ✓ | ✓ | · | · | · | · | · |
| **Strip Theory & Roll Co-Design** (`lamx seakeeping rao\|irregular\|strip-opt\|roll-opt`) | ✓ | ✓ | ◐ | · | · | · | · | ✓ | ✓ | · |
| **Single-Phase LES** (`lamx les`) | · | ✓ | · | ✓ | ✓ | ✓ | · | · | · | ✓ |
| **Two-Phase VOF — Fixed-Body & Foils** (`lamx interfoam`) | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ | · | ✓ |
| **Two-Phase VOF — 6-DOF Wave Basin** (`lamx seakeeping tank\|multifidelity`) | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ | ✓ | ✓ |

- **FS / Wake:** `◐` denotes a flat waterplane, linearized waves, or a single-valued nonlinear σ-grid free surface (`lamx hullwave`) that cannot overturn or break; `✓` denotes full nonlinear two-phase VOF. Lifting wakes cover explicit trailing Kutta/VLM vortex sheets and resolved viscous vorticity.
- **RegW / IrrW / Turb:** Regular Stokes/Airy waves, directional JONSWAP irregular seas, and turbulence models — Vreman/WALE LES in `lamx les`; switchable Menter `k-ω SST` (with automatic wall functions, Larsen–Fuhrman wave limiter, and Egorov free-surface damping), Vreman LES, or SA in `lamx interfoam`; and Menter `k-ω SST` or SA in `lamx seakeeping tank|multifidelity`, on both uniform and rectilinear stretched grids.
- **High-speed CFL bounds:** Both Two-Phase VOF modes use CFL-adaptive VOF sub-stepping (`2..16` MULES or `1..8` PLIC Strang pairs, unclipped to `Co_face ≤ 2.64`), point-implicit momentum stabilization, an overflow guard at `±2.5 Δx/Δt`, and GPU CFL diagnostics, verified fault-free up to `U = 10–15 m/s` (`0` clip hits, `|dVol| ≤ 0.5%`).

---

## 4. Predicted Forces & Outputs

| Mode (`lamx`) | Hydr | R_W | Sq/T | Lift | Drag | Slam | Wv ζ | RAOs | Drft |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Hydrostatics** (`lamx hydro`) | ✓ | · | ◐ | · | · | · | · | · | · |
| **Potential Flow — Hull Wave & 6-DOF** (`lamx hullwave`) | ✓ | ✓ | ≈ | ≈ | ◐ | · | ✓ | ≈ | ≈ |
| **Potential Flow — Differentiable Hull & Foil** (`lamx hullwave opt\|seakeeping`, `foil`) | ✓ | ✓ | ≈ | ≈ | ≈ | · | · | ≈ | · |
| **Potential Flow — Propeller & Self-Propulsion** (`lamx prop`, `self-prop`) | · | · | · | ≈ | ≈ | · | · | · | · |
| **Strip Theory & Roll Co-Design** (`lamx seakeeping rao\|irregular\|strip-opt\|roll-opt`) | ✓ | · | · | · | · | ≈ | · | ≈ | ≈ |
| **Single-Phase LES** (`lamx les`) | · | · | · | △ | △ | · | · | · | · |
| **Two-Phase VOF — Fixed-Body & Foils** (`lamx interfoam`) | · | · | · | ≈ | ◐ | ≈ | ✓ | · | · |
| **Two-Phase VOF — 6-DOF Wave Basin** (`lamx seakeeping tank\|multifidelity`) | ✓ | ≈ | ≈ | · | ≈ | · | ✓ | ≈ | ≈ |

### Why Specific Cells Are `≈`, `◐`, or `△`

- **Hydrostatics (`lamx hydro`):** Mesh-exact 3D divergence-theorem hydrostatics (`2.4e-16` vs. Scribanti) on arbitrary closed topologies including multihulls and moonpools. `Sq/T` is `◐` because it balances static or externally prescribed loads only.
- **Potential Flow — Hull Wave & 6-DOF (`lamx hullwave`):** Nonlinear σ-grid potential flow with waterline-clipped harmonic WLS, wet-to-dry transom ventilation, ITTC-1978 / Insel–Molland form-factor resistance, VLM foils, and 6-DOF seakeeping. Meets the `15%` EFD resistance target across NPL 4b monohull (`9/9`), NPL 4b catamaran (`20/20`, `MAPE 5.8%`), Athena (`10/10`), Series 60 (`4/4`), DTMB 5415 (`2/2`), and Hummingbird `HB-3b` (`3/3` vs. OpenFOAM), while bluff/low-`Fn` hulls (KCS `C_w`) and inviscid resonance flanks (Journée `λ/L = 1.00`, KCS `C3/C4`) keep `Drag`, `Sq/T`, `Lift`, `RAOs`, and `Drft` at `◐` or `≈`.
- **Potential Flow — Differentiable Hull & Foil (`lamx hullwave opt|seakeeping`, `lamx foil`):** Optimization-ready `@grad` steady 0/2-DOF wave + transom drag, steady single/multi-surface 3D VLM hydrofoil co-design, and time-domain 6-DOF seakeeping (`hullwave_grad_td.lay`). Matches forward Potential Flow and exhaustive G4 central-FD checks across all kernels, with inviscid physics and no direct towing-tank sweep yet (`≈`).
- **Potential Flow — Propeller & Self-Propulsion (`lamx prop`, `lamx self-prop`):** End-to-end `@grad` cyclic-symmetric open-water propeller VLM plus ITTC-78 self-propulsion and 3D actuator-disk coupling. Matches PPTC VP1304 at `J = 1.00` (`K_T -0.3%`, `10 K_Q +3.1%`) and JBC self-propulsion (`n_SP +0.47%`), but assumes steady uniform inflow with empirical profile drag (`Lift`, `Drag` are `≈`).
- **Strip Theory & Roll Co-Design (`lamx seakeeping rao|irregular|strip-opt|roll-opt`):** Linear frequency-domain 6-DOF STF strip theory with Lewis added mass, Ikeda roll damping, directional JONSWAP spectra, and Ochi bow slamming. Captures Wigley IV and S-175 trends cleanly in milliseconds, but linear strip theory omits 3D end effects and nonlinear steepness (`RAOs`, `Drft`, `Slam` are `≈`).
- **Single-Phase LES (`lamx les`):** Accurate on 3D Taylor–Green Vortex DNS decay and relative tandem-foil downwash (`-29%` to `-33%`), but coarse staircase bounce-back under-predicts absolute foil `C_L` (`△`). Newer SDF + Spalding kernels fix negative drag (`L/D = 7.44`) but are not yet wind-tunnel calibrated.
- **Two-Phase VOF — Fixed-Body & Foils (`lamx interfoam`):** Validated on MARIN 3D dam break (`H4`/`H2` wave probes within `5.5–15 mm`, `P1` slamming peak `-7.8%` to `-13.6%`, so `Slam` is `≈`). Sharp fluid-side GCIBM + rectilinear stretched `k-ω SST` & MYC-PLIC hit `≤ 15%` EFD across DARPA SUBOFF (`9/9`, `+0.9%..+7.6%`), Glasgow SWATH (`16/16`), 12 transom cases (`42/48`, `11/12` speeds with SST), HB-5 (`-1.3%..-1.9%`), and 3D AMC NACA 0009 (`8/9` targets on `s128`), while very low-`Fn` bluff hulls (`DTC`, `KVLCC2`) still sit high at `246k` cells (`Drag` is `◐`, `Lift` is `≈`). Optional Schnerr–Sauer cavitation is restricted to submerged liquid/vapor domains.
- **Two-Phase VOF — 6-DOF Wave Basin (`lamx seakeeping tank|multifidelity`):** Smooth cut-cells with `k-ω SST`, MYC-PLIC, Stage-2 Hybrid stretched kernels, and HullWave→VOF warm-start match Wigley hydrostatics (`≤ 0.84%`), irregular `H_s` (`95.7–96.6%`), `10/11` deep-water Journée Wigley IV EFD targets (`≤ 4.6%` heave, `≤ 8.6%` `σ_aw`), and Hummingbird head-wave motions. Broader hull/heading EFD coverage and `1.23×` calm drag keep force and motion cells at `≈`.

---

## 5. V&V Status Summary

See the [V&V Framework](validation.html) page for Verification ($E_3, E_4$), 4-tier Empirical Validation Pyramids ($E_1, E_2$), Calibration vs. Blind Validation separation, and PIRT gaps, plus [`validation/SCORECARD.md`](../validation/SCORECARD.md).

| Mode (`lamx`) | Empirical Validation (EFD) | Verification (Analytic / DNS / Cross-Code) | Key V&V Evidence |
|---|:---:|:---:|---|
| **Hydrostatics** (`lamx hydro`) | ◐ | ✓ | **Blind EFD 6/6** (Mean V 0.970): NPL 10-model, Series 60, Fridsma A, DSYHS 01/16/19/20; exact Scribanti (`2.4e-16`), Wigley (`0.06%`), Hummingbird (`0.00%`), `@grad` FD |
| **Potential Flow — Hull Wave & 6-DOF** (`lamx hullwave`) | ◐ | ✓ | **EFD 74/95** (Blind 24/44, Cal 50/51, Mean V 0.804): NPL 4b mono (`9/9`) & cat (`20/20`, `5.8%` MAPE), Athena (`10/10`), Series 60, DTMB 5415, Wigley (`6/6`), Journée, Hulme (`14/14`), HB-3b (`4/4` cross-code) |
| **Potential Flow — Differentiable Hull & Foil** (`lamx hullwave opt\|seakeeping`, `foil`) | · | ✓ | Exhaustive `@grad` FD across steady, VLM, foiling & 6-DOF TD (`794/794` coords, `med_rel 2.1e-11`); closed-loop hull (`-17.8% R_T`), 3-surface T-foil (`-22.7%` drag), and hull+VLM co-design verified on Metal GPU & STEP |
| **Potential Flow — Propeller & Self-Propulsion** (`lamx prop`, `self-prop`) | ◐ | ✓ | **Blind EFD 6/6** (Mean V 0.996): Tokyo 2015 JBC Case 1.5a (`n_SP +0.47%`, `K_T +0.37%`) & PPTC VP1304 (`K_T -0.3%`, `10 K_Q +3.1%`); `@grad` FD (`≤ 3.0e-7`); blade opt (`+3.14..+3.51 pts η_O`, `-4.5% P_D`) |
| **Strip Theory & Roll Co-Design** (`lamx seakeeping rao\|irregular\|strip-opt\|roll-opt`) | ◐ | ✓ | **Blind EFD 7/30** (Mean V 0.738): Journée Wigley IV (`5/6` heave) & ITTC S-175 (`0.04%` vol vs Capytaine); exact long-wave/dispersion limits & `@grad` FD (`3.35e-10` roll opt) |
| **Single-Phase LES** (`lamx les`) | · | ✓ | **Code/Sol Verif:** 256³ spectral DNS 3D Taylor–Green Vortex (`Re = 1600`, `0.0011–0.0017` KE RMSE, 3-grid GCI `p̃ = 2.14`) & tandem-foil downwash; no foil EFD yet |
| **Two-Phase VOF — Fixed-Body & Foils** (`lamx interfoam`) | ✓ | ✓ | **EFD 92/179** (Blind 31/51, Cal 61/128, Mean V 0.772): MARIN dam break, MYC-PLIC Stokes (`3.15%` loss), cavitation (`17/17`), SUBOFF (`9/9`), SWATH (`16/16`), 12 transoms (`42/48`), AMC NACA 0009 (`8/9` on `s128`), KCS wake (`L5`) |
| **Two-Phase VOF — 6-DOF Wave Basin** (`lamx seakeeping tank\|multifidelity`) | ◐ | ≈ | **EFD 35/68** (Blind 18/41, Cal 17/27, Mean V 0.761): Journée Wigley IV (`10/11`), Fridsma A (`7/9`), DTMB 5415 roll decay (`-0.1%`) & drift, Stage-2 Hybrid & HullWave→VOF warm-start (`2.45×` spin-up); 60 s JONSWAP `H_s` (`99.6%`) |

---

## 6. Typical Useful Run Time (Apple M4 Max)

| Mode (`lamx`) | Wall Time | Backend | Workload |
|---|---:|---|---|
| **Hydrostatics** (`lamx hydro`) | **`~6 ms`** | Metal (`df64`) | 4,096-angle 2-DOF `GZ` sweep *(pre-#256 8-vertex polygon benchmark; current `MeshTri[F64] + SE(3)` runs on Metal `df64` and C99 `F64`)* |
| **Potential Flow — Hull Wave & 6-DOF** (`lamx hullwave`) | **`~0.25 s`** | Metal (`f32`/`df64`) | Direct steady nonlinear solve (`180k` nodes `40 mm`: `0.19–0.38 s`; DTMB 5415 `4 s`; KCS `905k` `16 s`; 6-DOF RK4 `~0.7–0.9 s`/step) |
| **Potential Flow — Differentiable Hull & Foil** (`lamx hullwave opt`, `foil`) | **`~2.8 s`** | 1c C99 (`F64`) | `20.8k`-cell Wigley `@grad` VJP (`0.71 s` primal / `2.80 s` VJP 0-DOF; `0.46 s` 2-DOF primal; `0.8 ms` 3D VLM VJP) |
| **Potential Flow — Propeller & Self-Propulsion** (`lamx prop`, `self-prop`) | **`~52 ms`** | 1c C99 (`F64`) | 5-blade `8×4` PPTC VP1304 `@grad` VJP (`3.64 ms` primal / `52.0 ms` 54-param VJP; full blade opt `7.5 s`) |
| **Strip Theory & Roll Co-Design** (`lamx seakeeping rao`) | **`~2.9 ms`** | Metal (`df64`) | `1,024`-query (`128 freq × 8 heading`, `100`-station) 6-DOF RAO polar (`180×` faster than Python) |
| **Single-Phase LES** (`lamx les`) | **`~0.5 s`** | Metal (`f32`) | 2,600-step time-averaged tandem-foil wake (`332k` cells, `1,906 MLUPS`) |
| **Two-Phase VOF — Fixed-Body & Foils** (`lamx interfoam`) | **`~3.3 s`** | Metal (`f32`) | `1.11M`-cell breaking hydrofoil (`480` steps, `2,745 MDUPS`); `573k` MARIN dam break in `~6.4 s` (`3.62 ms`/step with 5-level MG) |
| **Two-Phase VOF — 6-DOF Wave Basin** (`lamx seakeeping tank`) | **`~46 s`** | Metal (`f32`) | Full 60 s irregular sea (`12k` steps, `164k` 4-wall basin; `~3–4 s` regular wave run) |

---

## 7. Archived Solvers & Legacy Internal Kernels

Superseded packages live under [`archive/`](../archive/README.md) (excluded from Bazel). A small set of legacy internal kernels remain in active `.lay` files strictly as golden parity oracles; see [`AGENTS.md`](../AGENTS.md) for contributor routing rules.

| Legacy Package / Kernel(s) | Status | Preferred `lamx` Replacement |
|---|---|---|
| `archive/lam_urans` | Archived solver | `lamx les` (single-phase wakes) or `lamx interfoam` (`k-ω SST` stretched GCIBM) |
| `archive/lam_wave_ib`, `lam_rankine`, `lam_kochin`, `lam_ad`, `lam_froude` | Archived solvers | `lamx hullwave` (3D nonlinear σ-grid + 6-DOF + `@grad`) & `lamx foil` / `lamx prop` |
| `if4_*prgh_poisson`, `sk4_prgh_poisson` | Legacy Jacobi Poisson (5×–80× slower) | Sync-free 5-level MG (`*_prgh_mg`) or 8-level FV MG-PCG (`*_poisson_pcg`) |
| `if1a/1b_cicsam_*`, `sk1a/1b_cicsam_*`, `vof1/2_mules_*` | Legacy algebraic VOF (4.2×–5.6× more damping) | Consistent Geometric MYC-PLIC (`if1_*plic_advect`, `sk1_*plic_advect`, `vof4_plic_*`) |
| Block-mask `if1..if6` on curved bodies | Staircase geometry (14–20% sphere error) | Sharp fluid-side GCIBM SDF pipeline (keep block-mask only for axis-aligned dam-break tanks) |
| `if2_sdf_*mom_sa_predict`, `sk2_*mom_sa_predict` on irregular waves / high-AoA foils | Attached-flow baseline | Menter `k-ω SST` (`*_mom_sst_*`) and Stage-2 Hybrid stretched kernels |
