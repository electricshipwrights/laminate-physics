# Laminate Physics — Solver Feature Matrix

**Legend:** `✓` validated / reliable · `≈` trends / uncalibrated · `◐` partial / restricted · `△` low absolute accuracy · `·` not supported

Side-by-side capability matrix for all eight active solver pipelines on `main` (omitting the `lam_` prefix, e.g. `hydro` = `lam_hydro`). Supporting CAD and geometry libraries (`lam_cad`, `lam_sdf_brick`, `lam_sdf_foil`), passive VOF advection testbeds (`lam_vof`), and archived solvers under [`archive/`](../archive/README.md) are omitted from the matrix; see [`docs/hydro-architecture.html`](hydro-architecture.html) for the shared architecture and [`AGENTS.md`](../AGENTS.md) for contributor routing rules. All runtimes were measured on an **Apple M4 Max** (Metal GPU or 1-core `clang -O3` C99).

---

## 1. Geometry Input

| Solver | Poly | Quad | Wake | Brick | Foil |
|---|:---:|:---:|:---:|:---:|:---:|
| `hydro` | ✓ | · | · | · | · |
| `hullwave` | · | ✓ | ✓ | ✓ | · |
| `hw_ad` | · | ✓ | ✓ | ✓ | · |
| `prop_ad` | · | ✓ | ✓ | · | · |
| `sk_strip` | ✓ | · | · | · | · |
| `les` | · | · | · | ✓ | ✓ |
| `interfoam` | · | · | · | ✓ | ✓ |
| `seakeep` | · | · | · | ✓ | ✓ |

- **Poly:** Closed outward triangle meshes (`MeshTri[F64]` + `SE(3)` `RigidPose[F64]` in `hydro`) or 2D hull cross-section station tables (`StripStation` in `sk_strip`).
- **Quad / Wake:** 3D body quad panels and trailing lifting-wake strips — vortex-lattice foil panels with circular-buffer or steady horseshoe wakes in `hullwave` / `hw_ad`, and cyclic helical propeller blades in `prop_ad`. (`hullwave` also accepts triangulated hull surfaces for waterline-clipped WLS quadrature.)
- **Brick / Foil:** Format-v2 two-level B-spline SDF bricks (sparse fine + coarse) and up to 4 analytic 3D H105 hydrofoils or struts. `les` and `interfoam` use these through their `*_sdf` kernels; their original whole-cell mask kernels remain for axis-aligned tanks and dam breaks.

---

## 2. Degrees of Freedom (DOF) & Differentiability

| Solver | 0DOF | 1DOF | 2DOF | Heel | 6DOF | AD:Pos | AD:Shp |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `hydro` | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ |
| `hullwave` | ✓ | ✓ | ✓ | ✓ | ✓ | · | · |
| `hw_ad` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `prop_ad` | ✓ | · | · | · | · | · | ✓ |
| `sk_strip` | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ |
| `les` | ✓ | · | · | · | · | · | · |
| `interfoam` | ✓ | · | · | · | · | · | · |
| `seakeep` | ✓ | ✓ | ✓ | ✓ | ✓ | · | · |

- **1DOF / 2DOF / Heel:** Heave equilibrium, coupled heave + pitch running trim, and large-angle heel or free-roll decay sweeps (`hydro`, `hullwave`, `hw_ad`, `sk_strip`, `seakeep`).
- **6DOF:** `hullwave` and `hw_ad` (`hullwave_grad_td.lay`) solve coupled 6-DOF acceleration potential with implicit modal added mass (and Revolve `@grad` checkpointing in `hw_ad`). `sk_strip` solves frequency-domain linear 6-DOF STF strip theory with `@grad` wrt station geometry. `seakeep` unlocks any DOF subset via `dof_mask` with optional soft mooring.

---

## 3. Cases & Physical Regimes Allowed

| Solver | V=0 | Calm | FS | Wake | Foil | 1-Ph | 2-Ph | RegW | IrrW | Turb |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `hydro` | ✓ | · | ◐ | · | · | · | · | · | · | · |
| `hullwave` | ✓ | ✓ | ◐ | ✓ | ✓ | · | · | ✓ | ✓ | · |
| `hw_ad` | ✓ | ✓ | ◐ | ✓ | ✓ | · | · | ✓ | ✓ | · |
| `prop_ad` | · | ✓ | · | ✓ | ✓ | · | · | · | · | · |
| `sk_strip` | ✓ | ✓ | ◐ | · | · | · | · | ✓ | ✓ | · |
| `les` | · | ✓ | · | ✓ | ✓ | ✓ | · | · | · | ✓ |
| `interfoam` | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ | · | ✓ |
| `seakeep` | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ | ✓ | ✓ |

- **V=0 / Calm:** Zero-speed flotation, roll decay, or dam breaks vs. calm-water forward speed (`V > 0`).
- **FS / Wake:** `◐` denotes a flat waterplane, linearized waves, or a single-valued nonlinear σ-grid free surface (`hullwave`, `hw_ad`) that cannot overturn or break; `✓` denotes full nonlinear two-phase VOF. Lifting wakes cover explicit trailing Kutta/VLM vortex sheets and resolved viscous vorticity.
- **Foil / 1-Ph / 2-Ph:** Submerged or surface-piercing foils and rotating propellers (`hullwave` M7, `hw_ad` VLM, `prop_ad`, `les`, `interfoam`, `seakeep`), separated into single-phase viscous vs. two-phase air–water VOF.
- **RegW / IrrW / Turb:** Regular Stokes/Airy waves, JONSWAP irregular seas, and turbulence models — Vreman/WALE LES in `les`; switchable Menter `k-ω SST` (with automatic wall functions, Larsen–Fuhrman wave limiter, and Egorov free-surface damping), Vreman LES, or SA in `interfoam`; and Menter `k-ω SST` or SA in `seakeep`, on both uniform and rectilinear stretched grids.
- **High-speed CFL bounds:** `interfoam` and `seakeep` use CFL-adaptive VOF sub-stepping (`2..16` MULES or `1..8` PLIC Strang pairs, unclipped to `Co_face ≤ 2.64`), point-implicit momentum stabilization, an overflow guard at `±2.5 Δx/Δt`, and GPU CFL diagnostics, verified fault-free up to `U = 10–15 m/s` (`0` clip hits, `|dVol| ≤ 0.5%`).

---

## 4. Predicted Forces & Outputs

| Solver | Hydr | R_W | Sq/T | Lift | Drag | Slam | Wv ζ | RAOs | Drft |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `hydro` | ✓ | · | ◐ | · | · | · | · | · | · |
| `hullwave` | ✓ | ✓ | ≈ | ≈ | ◐ | · | ✓ | ≈ | ≈ |
| `hw_ad` | ✓ | ✓ | ≈ | ≈ | ≈ | · | · | ≈ | · |
| `prop_ad` | · | · | · | ≈ | ≈ | · | · | · | · |
| `sk_strip` | ✓ | · | · | · | · | ≈ | · | ≈ | ≈ |
| `les` | · | · | · | △ | △ | · | · | · | · |
| `interfoam` | · | · | · | ≈ | ◐ | ≈ | ✓ | · | · |
| `seakeep` | ✓ | ≈ | ≈ | · | ≈ | · | ✓ | ≈ | ≈ |

### Why Specific Cells Are `≈`, `◐`, or `△`

- **`hydro`:** Mesh-exact 3D divergence-theorem hydrostatics (`2.4e-16` vs. Scribanti) on arbitrary closed topologies including multihulls and moonpools. `Sq/T` is `◐` because it balances static or externally prescribed loads only.
- **`hullwave`:** Nonlinear σ-grid potential flow with waterline-clipped harmonic WLS, wet-to-dry transom ventilation, ITTC-1978 / Insel–Molland form-factor resistance, VLM foils, and 6-DOF seakeeping. Meets the `15%` EFD resistance target across NPL 4b monohull (`9/9`), NPL 4b catamaran (`20/20`, `MAPE 5.8%`), Athena (`10/10`), Series 60 (`4/4`), DTMB 5415 (`2/2`), and Hummingbird `HB-3b` (`3/3` vs. OpenFOAM), while bluff/low-`Fn` hulls (KCS `C_w`) and inviscid resonance flanks (Journée `λ/L = 1.00`, KCS `C3/C4`) keep `Drag`, `Sq/T`, `Lift`, `RAOs`, and `Drft` at `◐` or `≈`.
- **`hw_ad`:** Optimization-ready `@grad` steady 0/2-DOF wave + transom drag, steady single/multi-surface 3D VLM hydrofoil co-design, and time-domain 6-DOF seakeeping (`hullwave_grad_td.lay`). Matches forward `hullwave` and exhaustive G4 central-FD checks across all kernels, with inviscid potential-flow physics and no direct towing-tank sweep yet (`≈`).
- **`prop_ad`:** End-to-end `@grad` cyclic-symmetric open-water propeller VLM (`prop_vlm_grad.lay`) plus ITTC self-propulsion and 3D actuator-disk coupling (`self_propulsion.lay`). Matches PPTC VP1304 at `J = 1.00` (`K_T -0.3%`, `10 K_Q +3.1%`) and JBC self-propulsion (`n_SP +0.47%`), but assumes steady uniform inflow with empirical profile drag (`Lift`, `Drag` are `≈`).
- **`sk_strip`:** Linear frequency-domain 6-DOF STF strip theory with Lewis added mass, Ikeda roll damping, directional JONSWAP spectra, and Ochi bow slamming. Captures Wigley IV and S-175 trends cleanly in milliseconds, but linear strip theory omits 3D end effects and nonlinear steepness (`RAOs`, `Drft`, `Slam` are `≈`).
- **`les`:** Accurate on 3D Taylor–Green Vortex DNS decay and relative tandem-foil downwash (`-29%` to `-33%`), but coarse staircase bounce-back under-predicts absolute foil `C_L` (`△`). Newer SDF + Spalding kernels fix negative drag (`L/D = 7.44`) but are not yet wind-tunnel calibrated.
- **`interfoam`:** Validated on MARIN 3D dam break (`H4`/`H2` wave probes within `5.5–15 mm`, `P1` slamming peak `-7.8%` to `-13.6%`, so `Slam` is `≈` because default SA misses `10%`). Sharp fluid-side GCIBM + rectilinear stretched `k-ω SST` & MYC-PLIC hit `≤ 15%` EFD across DARPA SUBOFF (`9/9`, `+0.9%..+7.6%`), Glasgow SWATH (`16/16`), 12 transom cases (`42/48`, `11/12` speeds with SST), HB-5 (`-1.3%..-1.9%`), and 3D AMC NACA 0009 (`8/9` targets), while very low-`Fn` bluff hulls (`DTC`, `KVLCC2`) still sit high at `246k` cells (`Drag` is `◐`, `Lift` is `≈`). Optional Schnerr–Sauer cavitation is restricted to submerged liquid/vapor domains.
- **`seakeep`:** Smooth cut-cells with `k-ω SST`, MYC-PLIC, Stage-2 Hybrid stretched kernels, and HullWave→VOF warm-start match Wigley hydrostatics (`≤ 0.84%`), irregular `H_s` (`95.7–96.6%`), `10/11` deep-water Journée Wigley IV EFD targets (`≤ 4.6%` heave, `≤ 8.6%` `σ_aw`), and Hummingbird head-wave motions. Broader hull/heading EFD coverage and `1.23×` calm drag keep force and motion cells at `≈`.

---

## 5. Validation Status

See [`docs/validation.html`](validation.html) for interactive charts and [`validation/SCORECARD.md`](../validation/SCORECARD.md) for full run ledgers.

| Solver | Tow-Tank / Lab EFD | Analytic / DNS / Cross-Code | Key Benchmarks Checked |
|---|:---:|:---:|---|
| `hydro` | ◐ | ✓ | Static hull tables (NPL 10-model, Hummingbird `0.00%`, DSYHS, Series 60, S-175 `0.04%`, Fridsma A); exact Scribanti (`2.4e-16`), Wigley (`0.06%`), `@grad` FD |
| `hullwave` | ◐ | ✓ | **68/89 Lab EFD & 6/6 Cross-Code met:** NPL 4b mono (`9/9`) & cat tunnel (`20/20`, `MAPE 5.8%`), Athena (`10/10`), Series 60 (`4/4`), DTMB 5415 (`2/2`), Hummingbird `HB-3b` (`4/4` vs OpenFOAM), Kajitani Wigley (`6/6`), Journée Wigley IV (`5/6` RAOs, 6-pt `σ_aw`, JONSWAP), DTMB 5512 roll decay (`-0.81%`) + bilge-keel damping, Hulme hemisphere (`14/14`), Wadlin & wind-tunnel VLM foils |
| `hw_ad` | · | ✓ | Exhaustive G4 `@grad` FD across steady, VLM, foiling, and 6-DOF time-domain kernels (`794/794` TD coords, `med_rel 2.1e-11`); Wigley primal agreement (`+0.8..3.0%`); closed-loop B-spline hull (`-17.8% R_T`), 3-surface `35 kt` T-foil (`-22.7%` drag), and hull+VLM co-design (`-52.9% R_T`) verified in forward Metal GPU & AP214 STEP |
| `prop_ad` | ◐ | ✓ | 5-blade PPTC VP1304 (`K_T -0.3%`, `10 K_Q +3.1%`) & Tokyo 2015 JBC Case 1.5a (`n_SP +0.47%`, `K_T +0.37%`); G4 FD across `170` + `180` coords (`≤ 3.0e-7`); constrained blade opt (`+3.14` / `+3.51 pts η_O`, `-4.5% P_D`) cross-checked in unsteady M7 VLM (`0.0004` parity) & exported to AP214 STEP |
| `sk_strip` | ◐ | ✓ | Journée Wigley IV (`5/6` heave `< 15%`, vol `0.00%`) & ITTC S-175 (`10/20` linear STF checks, vol `0.04%` vs Capytaine); exact long-wave limits, shallow dispersion (`1.7e-12`), spectral parity (`4.4e-16`), `3/3` `@grad` G4 FD |
| `les` | · | ✓ | 256³-eq DNS 3D Taylor–Green Vortex (`Re = 1600`, `0.0011–0.0017` KE RMSE) and tandem-foil wake downwash; no foil EFD yet |
| `interfoam` | ✓ | ✓ | SPHERIC/MARIN 3D dam break (`H4`/`H2`/`P1`); consistent MYC-PLIC Stokes waves (`3.15%` 3-period loss); submerged cavitation (`17/17`); stretched GCIBM `k-ω SST` on SUBOFF (`9/9`, `+0.9%..+7.6%`), SWATH (`16/16`), 12 transom cases (`42/48`, Athena `6/6`, NPL 4b `4/4`), 6-hull suite (`13/32`: KCS/DSYHS/Fridsma met), HB-5 (`-1.3%..-1.9%`), HB-9 (`4/4` shifts), and 2D/3D foils (Helmbold `2/2`, AMC NACA 0009 `8/9`) |
| `seakeep` | ◐ | ≈ | Deep-water Journée Wigley IV (`10/11` targets: heave `≤ 4.6%`, `σ_aw ≤ 8.6%`), Fridsma A waves (`7/9`), DTMB 5415 roll decay (`-0.1%`) & stretched SIMMAN drift (`5/10`), stretched Series 62 planing (`Fn_h < 0.50`), Stage-2 Hybrid (`-22..-37 pp` drag cut), HullWave→VOF warm-start (`2.45×` spin-up); analytic Wigley hydrostatics, `4/4` JONSWAP `H_s`, and `7/8` STF RAOs |

**Formal V&V & Hierarchy:** Code verification (MMS, symmetry/shift consistency), solution verification (3-grid Roache GCI), and SQE kernel coverage (`263/265` active kernels) are tracked separately from empirical EFD validation via `scripts/validate_mms_and_consistency.py`, `scripts/validate_solution_verification.py`, `bazel/check_verification_coverage.py`, and [`validation/VV_HIERARCHY.md`](../validation/VV_HIERARCHY.md).

---

## 6. Typical Useful Run Time (Apple M4 Max, `origin/main`)

| Solver | Wall Time | Backend | What That Run Is |
|---|---:|---|---|
| `hydro` | **`~6 ms`** | Metal (`df64`) | Pre-#256 4,096-angle station-polygon GZ benchmark (`5.18 ms` GPU / `5.79 ms` wall; `47.3 ms` C99); current `MeshTri[F64] + SE(3)` kernels run on Metal `df64` and C99 `F64` |
| `hullwave` | **`~0.25 s`** | Metal (`f32`/`df64`) | Direct steady nonlinear solve (`180k` nodes `40 mm`: `0.19–0.38 s` cut-cell, `0.6–0.9 s` w/ M6 WLS; DTMB 5415 `4 s`; KCS `905k` `16 s`; coupled 6-DOF RK4 `~0.7–0.9 s`/step) |
| `hw_ad` | **`~2.8 s`** | 1c C99 (`F64`) | `20.8k`-cell Wigley `@grad` VJP (`0.71 s` primal / `2.80 s` VJP 0-DOF; `0.46 s` 2-DOF primal; `0.8 ms` 3D VLM VJP) |
| `prop_ad` | **`~52 ms`** | 1c C99 (`F64`) | 5-blade `8×4` PPTC VP1304 `@grad` VJP (`3.64 ms` primal / `52.0 ms` 54-param VJP; full blade opt `7.5 s`; `203k`-cell GPU actuator disk `0.28 ms`) |
| `sk_strip` | **`~2.9 ms`** | Metal (`df64`) | `1,024`-query (`128 freq × 8 heading`, `100`-station) 6-DOF RAO polar (`2.85 ms` GPU vs `50.9 ms` C99 / `512.5 ms` Python = `180×` over Python) |
| `les` | **`~0.5 s`** | Metal (`f32`) | 2,600-step time-averaged tandem-foil wake (`332k` cells, `1,906 MLUPS`) |
| `interfoam` | **`~3.3 s`** | Metal (`f32`) | `1.11M`-cell breaking hydrofoil (`480` steps, `2,745 MDUPS`); `573k` MARIN dam break runs in `~6.4 s` (`3.62 ms`/step with 5-level MG) |
| `seakeep` | **`~46 s`** | Metal (`f32`) | Full 60 s irregular sea (`12k` steps, `164k` 4-wall basin; `~3–4 s` regular wave run) |

---

## 7. Superseded Solvers & Internal Kernels (Do Not Use for New Work)

Superseded solver packages live under [`archive/`](../archive/README.md) (excluded from Bazel and `//:studio_lamps`). A small set of legacy kernels remain in active `.lay` files strictly as golden parity oracles or regression baselines; see [`AGENTS.md`](../AGENTS.md) for contributor routing rules.

| Legacy Kernel(s) / Package | Status | Preferred Replacement |
|---|---|---|
| `archive/lam_urans` | Archived solver | `lam_les` (single-phase 3D wakes/TGV) or `lam_interfoam` SDF + `if2_sdf_mom_sst_predict` |
| `archive/lam_wave_ib`, `archive/lam_rankine`, `archive/lam_kochin`, `archive/lam_ad`, `archive/lam_froude` (+ `archive/stdlib/panels.{lam,lay}`) | Archived solvers | `lam_hullwave` (3D nonlinear σ-grid + 6-DOF + WLS + VLM) & `lam_hullwave/hullwave_grad{,_2dof,_foiling}.lay` |
| `if4_prgh_poisson`, `if4_sdf_prgh_poisson`, `sk4_prgh_poisson` | Legacy Jacobi Poisson (5×–80× slower) | Sync-free 5-level MG (`if4_prgh_mg`, `if4_sdf_prgh_mg`, `sk4_prgh_mg`) or 8-level FV MG-PCG (`*_poisson_pcg`) |
| `if1a/if1b_cicsam_*`, `if1a/if1b_sdf_cicsam_*`, `sk1a/sk1b_cicsam_*` | Legacy split-step CICSAM–MULES (4.2×–5.6× more wave damping) | Consistent Geometric MYC-PLIC (`if1_*plic_advect`, `sk1_*plic_advect`, `if5_sdf_*plic_vof_vel_step`) or coupled `if5_*vof_vel_step` / `sk5_*vof_vel_step` |
| `vof1_mules_limiters`, `vof2_mules_advance` | Legacy algebraic MULES testbed | 3D Geometric MYC-PLIC Strang pair (`vof4_plic_xyz` + `vof4_plic_zyx`); keep `vof3_evolve_two_level_f64` only for `@grad` VOF differentiation |
| Block-mask `if1..if6` on curved hulls/foils | Staircase geometry (14–20% sphere buoyancy error) | Sharp fluid-side GCIBM SDF pipeline (`if0_sdf..if6_sdf` & stretched `if0..if6_sdf_stretched_*`); keep block-mask only for axis-aligned tanks/boxes |
| `sk0_sdf_brick_hull`, `sk0_sdf_brick_craft` | Legacy format-v1 dense brick | Format-v2 two-level sparse-fine + coarse (`sk0_sdf_{stretched_,}two_level_hull`, `sk0_sdf_two_level_craft`) |
| `if2_sdf_*mom_sa_predict`, `sk2_*mom_sa_predict` on irregular waves / high-AoA foils | Faster attached-flow baseline (~2.5×/step, zero aux buffer) | Menter `k-ω SST` (`if2_sdf_*mom_sst_*`, `sk2_*mom_sst_*`), and Stage-2 Hybrid (`sk2_stretched_mom_sst_hybrid_predict` + `sk6_stretched_forces_moments_hybrid`) for moving curved hulls on stretched grids |
