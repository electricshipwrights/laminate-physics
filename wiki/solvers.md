+++
title = "Capability Matrix"
slug = "solvers"
category = "Methods & Formats"
summary = "Symbol-by-symbol comparison of geometry inputs, DOFs, reverse-mode @grad, physical regimes, predicted forces, V&V status, and Apple M4 Max runtimes across all seven active lamx modes (1-to-1 parity with docs/SOLVERS.md)."
aliases = ["Solvers", "Capabilities", "Solver Capabilities", "SOLVERS.md"]
nav_order = 6
wide = true

[infobox]
subtitle = "1-to-1 Parity with docs/SOLVERS.md"
[[infobox.rows]]
label = "Legend"
value = "`✓` validated · `≈` trends · `◐` partial · `△` low abs. · `·` none"
[[infobox.rows]]
label = "Active modes"
value = "7 canonical `lamx` modes across 4 tiers"
[[infobox.rows]]
label = "Legacy kernels"
value = "None (all retired)"
[[infobox.rows]]
label = "Reference HW"
value = "Apple M4 Max (Metal GPU / 1-core C99)"
[[infobox.rows]]
label = "Markdown source"
value = "[`docs/SOLVERS.md`](SOLVERS.md)"
+++

A straightforward comparison of geometry inputs, degrees of freedom, physical regimes, force outputs, V&V status, and Apple M4 Max runtimes across the seven active `lamx` solver modes. Symbols stay in exact **1-to-1 parity** with [`docs/SOLVERS.md`](SOLVERS.md).

**Legend:** `✓` validated / reliable · `≈` trends / uncalibrated · `◐` partial / restricted · `△` low absolute accuracy · `·` not supported

All modes run inside [[CLI & Workflows (lamx)|`lamx`]] over shared geometry from `lamx cad`, `lamx hull`, and `lamx sdf` ([[SDFBrick]]). See [[Unified Hydrodynamic Architecture]] for how they share `stdlib` and connect via the [[6-DOF Seakeeping|HullWave→VOF warm-start]] bridge.

## 1. Geometry input

| Mode (`lamx`) | Poly | Quad | Wake | Brick | Foil |
|---|:---:|:---:|:---:|:---:|:---:|
| **[[Hydrostatics & Hull CAD\|Hydrostatics]]** (`lamx hydro`) | ✓ | · | · | · | · |
| **[[HullWave\|Potential Flow — Hull Wave, 6-DOF & Foils]]** (`lamx hullwave`, `foil`) | · | ✓ | ✓ | ✓ | · |
| **[[Propellers & Self-Propulsion\|Potential Flow — Propeller & Self-Propulsion]]** (`lamx prop`, `self-prop`) | · | ✓ | ✓ | · | · |
| **[[Strip Theory & Roll Co-Design\|Strip Theory & Roll Co-Design]]** (`lamx seakeeping rao\|irregular\|strip-opt\|roll-opt`) | ✓ | · | · | · | · |
| **[[Single-Phase LES]]** (`lamx les`) | · | · | · | ✓ | ✓ |
| **[[InterFoam VOF\|Two-Phase VOF — Fixed-Body & Foils]]** (`lamx interfoam`) | · | · | · | ✓ | ✓ |
| **[[6-DOF Seakeeping\|Two-Phase VOF — 6-DOF Wave Basin]]** (`lamx seakeeping tank\|multifidelity`) | · | · | · | ✓ | ✓ |

- **Poly:** Closed outward triangle meshes (`MeshTri[F64]` + `SE(3)` in `lamx hydro`) or 2D station tables (`StripStation` in `lamx seakeeping rao|irregular|strip-opt`).
- **Quad / Wake:** 3D body quad panels and trailing lifting-wake strips (VLM foils in `lamx hullwave`/`foil`, cyclic helical blades in `lamx prop`; `lamx hullwave` also accepts triangulated hulls for clipped-surface WLS).
- **Brick / Foil:** Format-v2 two-level [[SDFBrick]]s and up to 4 analytic 3D H105 hydrofoils or struts.

## 2. Degrees of freedom & `@grad`

| Mode (`lamx`) | 0DOF | 1DOF | 2DOF | Heel | 6DOF | AD:Pos | AD:Shp |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **[[Hydrostatics & Hull CAD\|Hydrostatics]]** (`lamx hydro`) | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ |
| **[[HullWave\|Potential Flow — Hull Wave, 6-DOF & Foils]]** (`lamx hullwave`, `foil`) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| **[[Propellers & Self-Propulsion\|Potential Flow — Propeller & Self-Propulsion]]** (`lamx prop`, `self-prop`) | ✓ | · | · | · | · | · | ✓ |
| **[[Strip Theory & Roll Co-Design\|Strip Theory & Roll Co-Design]]** (`lamx seakeeping rao\|irregular\|strip-opt\|roll-opt`) | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ |
| **[[Single-Phase LES]]** (`lamx les`) | ✓ | · | · | · | · | · | · |
| **[[InterFoam VOF\|Two-Phase VOF — Fixed-Body & Foils]]** (`lamx interfoam`) | ✓ | · | · | · | · | · | · |
| **[[6-DOF Seakeeping\|Two-Phase VOF — 6-DOF Wave Basin]]** (`lamx seakeeping tank\|multifidelity`) | ✓ | ✓ | ✓ | ✓ | ✓ | · | · |

See [[Reverse-mode @grad]] for details on compile-time adjoint VJPs and Revolve 6-DOF time-domain checkpointing.

## 3. Physical regimes allowed

| Mode (`lamx`) | V=0 | Calm | FS | Wake | Foil | 1-Ph | 2-Ph | RegW | IrrW | Turb |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **[[Hydrostatics & Hull CAD\|Hydrostatics]]** (`lamx hydro`) | ✓ | · | ◐ | · | · | · | · | · | · | · |
| **[[HullWave\|Potential Flow — Hull Wave, 6-DOF & Foils]]** (`lamx hullwave`, `foil`) | ✓ | ✓ | ◐ | ✓ | ✓ | · | · | ✓ | ✓ | · |
| **[[Propellers & Self-Propulsion\|Potential Flow — Propeller & Self-Propulsion]]** (`lamx prop`, `self-prop`) | · | ✓ | · | ✓ | ✓ | · | · | · | · | · |
| **[[Strip Theory & Roll Co-Design\|Strip Theory & Roll Co-Design]]** (`lamx seakeeping rao\|irregular\|strip-opt\|roll-opt`) | ✓ | ✓ | ◐ | · | · | · | · | ✓ | ✓ | · |
| **[[Single-Phase LES]]** (`lamx les`) | · | ✓ | · | ✓ | ✓ | ✓ | · | · | · | ✓ |
| **[[InterFoam VOF\|Two-Phase VOF — Fixed-Body & Foils]]** (`lamx interfoam`) | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ | · | ✓ |
| **[[6-DOF Seakeeping\|Two-Phase VOF — 6-DOF Wave Basin]]** (`lamx seakeeping tank\|multifidelity`) | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ | ✓ | ✓ |

- **FS / Wake:** `◐` denotes a flat waterplane, linearized waves, or a single-valued nonlinear σ-grid free surface (`lamx hullwave`) that cannot overturn or break; `✓` denotes full nonlinear two-phase VOF.
- **High-speed CFL bounds:** Both two-phase VOF modes use CFL-adaptive MYC-PLIC Strang sub-stepping (`1..8` pairs, unclipped to `Co_face ≤ 2.64`), point-implicit momentum stabilization, and an overflow guard at `±2.5 Δx/Δt`, verified fault-free up to `U = 10–15 m/s` (`0` clip hits, `|dVol| ≤ 0.5%`).

## 4. Predicted forces, outputs & caveats

| Mode (`lamx`) | Hydr | R_W | Sq/T | Lift | Drag | Slam | Wv ζ | RAOs | Drft |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **[[Hydrostatics & Hull CAD\|Hydrostatics]]** (`lamx hydro`) | ✓ | · | ◐ | · | · | · | · | · | · |
| **[[HullWave\|Potential Flow — Hull Wave, 6-DOF & Foils]]** (`lamx hullwave`, `foil`) | ✓ | ✓ | ≈ | ≈ | ◐ | · | ✓ | ≈ | ≈ |
| **[[Propellers & Self-Propulsion\|Potential Flow — Propeller & Self-Propulsion]]** (`lamx prop`, `self-prop`) | · | · | · | ≈ | ≈ | · | · | · | · |
| **[[Strip Theory & Roll Co-Design\|Strip Theory & Roll Co-Design]]** (`lamx seakeeping rao\|irregular\|strip-opt\|roll-opt`) | ✓ | · | · | · | · | ≈ | · | ≈ | ≈ |
| **[[Single-Phase LES]]** (`lamx les`) | · | · | · | △ | △ | · | · | · | · |
| **[[InterFoam VOF\|Two-Phase VOF — Fixed-Body & Foils]]** (`lamx interfoam`) | · | · | · | ≈ | ◐ | ≈ | ✓ | · | · |
| **[[6-DOF Seakeeping\|Two-Phase VOF — 6-DOF Wave Basin]]** (`lamx seakeeping tank\|multifidelity`) | ✓ | ≈ | ≈ | · | ≈ | · | ✓ | ≈ | ≈ |

- **Hydrostatics (`lamx hydro`):** Mesh-exact 3D divergence-theorem hydrostatics (`2.4e-16` vs Scribanti). `Sq/T` is `◐` because it balances static or externally prescribed loads only.
- **[[HullWave]] (`lamx hullwave`, `lamx foil`):** Meets the 15% EFD target across NPL 4b mono (`9/9`) & cat (`20/20`, `5.8%` MAPE), Athena (`10/10`), Series 60 (`4/4`), [[DTMB 5415]] (`2/2`), [[Wigley Hull]] (`6/6`), and [[Hummingbird (NACRA F18)|HB-3b]] (`3/3`), while bluff/low-*F*<sub>n</sub> hulls (KCS `C_w`) and inviscid resonance flanks keep `Drag`, `Sq/T`, `Lift`, `RAOs`, and `Drft` at `◐` or `≈`.
- **[[Propellers & Self-Propulsion]] (`lamx prop`, `self-prop`):** Matches [[JBC & PPTC VP1304|PPTC VP1304]] (`K_T −0.3%`, `10 K_Q +3.1%`) and JBC (`n_SP +0.47%`), but assumes steady uniform inflow with empirical profile drag (`Lift`, `Drag` are `≈`).
- **[[Strip Theory & Roll Co-Design]]:** Captures Wigley IV and S-175 trends in milliseconds, but linear strip theory omits 3D end effects and steepness (`RAOs`, `Drft`, `Slam` are `≈`).
- **[[Single-Phase LES]] (`lamx les`):** Accurate on 3D TGV DNS decay and tandem-foil downwash, but coarse staircase bounce-back under-predicts absolute foil `C_L` (`△`); SDF + Spalding kernels are not yet wind-tunnel calibrated.
- **[[InterFoam VOF]] (`lamx interfoam`):** Validated on [[MARIN Dam Break & LeVeque Swirl|MARIN dam break]] (`P1 −7.8%..−13.6%`, `Slam` `≈`), DARPA SUBOFF (`6/6`), Glasgow SWATH (`16/16`), 12 transoms (`11/12` SST), HB-5 (`−5.7%` SST), and 3D AMC NACA 0009 (`C_D −3.6..+5.4%`), while very low-*F*<sub>n</sub> bluff hulls (`DTC`, `KVLCC2`) still sit high at 246k cells (`Drag` `◐`, `Lift` `≈`).
- **[[6-DOF Seakeeping]] (`lamx seakeeping tank\|multifidelity`):** Matches [[Wigley Hull|Journée Wigley IV]] (`10/11`), irregular `H_s` (`95.7–99.6%`), [[DTMB 5415]] roll decay (`−0.1%`), and Hummingbird head waves; broader heading EFD coverage and `1.23×` calm drag keep force/motion cells at `≈`.

## 5. V&V status summary

Live empirical [[Mean V]] figures from `validation/scorecard.json` (see [[Verification & Validation]] and [Scorecard](scorecard.html)):

| Mode (`lamx`) | Empirical (EFD) | Verif. (Analytic/DNS/Cross-Code) | Live Empirical Mean V (n) | Gates Met |
|---|:---:|:---:|---:|---:|
| **[[Hydrostatics & Hull CAD\|Hydrostatics]]** | ◐ | ✓ | {{scorecard.solver:hydro.mean_v}} ({{scorecard.solver:hydro.emp_n}}) | {{scorecard.solver:hydro.gates}} |
| **[[HullWave]] & Foils** | ◐ | ✓ | {{scorecard.solver:hullwave.mean_v}} ({{scorecard.solver:hullwave.emp_n}}) | {{scorecard.solver:hullwave.gates}} |
| **[[Propellers & Self-Propulsion]]** | ◐ | ✓ | {{scorecard.solver:prop.mean_v}} ({{scorecard.solver:prop.emp_n}}) | {{scorecard.solver:prop.gates}} |
| **[[Strip Theory & Roll Co-Design]]** | ◐ | ✓ | {{scorecard.solver:strip.mean_v}} ({{scorecard.solver:strip.emp_n}}) | {{scorecard.solver:strip.gates}} |
| **[[Single-Phase LES]]** | · | ✓ | Verif. only | — |
| **[[InterFoam VOF]]** | ✓ | ✓ | {{scorecard.solver:interfoam.mean_v}} ({{scorecard.solver:interfoam.emp_n}}) | {{scorecard.solver:interfoam.gates}} |
| **[[6-DOF Seakeeping]]** | ◐ | ≈ | {{scorecard.solver:seakeeping.mean_v}} ({{scorecard.solver:seakeeping.emp_n}}) | {{scorecard.solver:seakeeping.gates}} |

## 6. Typical runtimes (Apple M4 Max)

| Mode (`lamx`) | Wall Time | Backend | Workload |
|---|---:|---|---|
| **[[Hydrostatics & Hull CAD\|Hydrostatics]]** | `~6 ms` | Metal (`df64`) | 4,096-angle 2-DOF `GZ` sweep |
| **[[HullWave]]** | `0.2–0.4 s` | Metal GPU | Direct steady wave drag (`40 mm` grid) |
| **[[Propellers & Self-Propulsion]]** | `52 ms` / `7.5 s` | C99 `f64` | Single VJP eval / full constrained blade `@grad` opt |
| **[[Strip Theory & Roll Co-Design]]** | `< 5 ms` | C99 `f64` | Multi-heading 6-DOF RAO polar + JONSWAP |
| **[[Single-Phase LES]]** | `~0.5 s` | Metal GPU | 3D submerged wake / TGV decay |
| **[[InterFoam VOF]]** | `0.85–3.6 s` | Metal GPU | 200–246k stretched hull or 3D hydrofoil angle |
| **[[6-DOF Seakeeping]]** | `5.2–46 s` | Metal GPU | 8 s regular head-wave run / 8-case parametric sweep |

## 7. Legacy internal kernels

None — all legacy voxel, uniform-grid, Spalart–Allmaras, Coupled-MULES, Jacobi Poisson, CSF, and cavitation kernels have been retired in favor of the rectilinear stretched cut-cell pipelines above.
