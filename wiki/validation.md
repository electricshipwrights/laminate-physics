+++
title = "Verification & Validation"
slug = "validation"
category = "Verification & Validation"
summary = "ASME V&V 20 and Oberkampf & Trucano verification and validation framework for Laminate Physics: code/solution/cross-code verification, 4-tier empirical pyramids, L1-L5 specificity, and open PIRT gaps."
aliases = ["V&V", "Validation", "Verification", "ASME V&V 20", "PIRT"]
nav_order = 1

[infobox]
subtitle = "ASME V&V 20 & Oberkampf-Trucano"
[[infobox.rows]]
label = "Empirical Mean V"
value = "**{{scorecard.emp_mean_v}}** (n = {{scorecard.emp_n}})"
[[infobox.rows]]
label = "Blind EFD Mean V"
value = "**{{scorecard.blind_mean_v}}** (n = {{scorecard.blind_n}})"
[[infobox.rows]]
label = "Empirical gates"
value = "{{scorecard.emp_gates}} met"
[[infobox.rows]]
label = "Verification Mean V"
value = "**{{scorecard.verif_mean_v}}** (n = {{scorecard.verif_n}})"
[[infobox.rows]]
label = "Native suites"
value = "36 suites (`lamx validate list`)"
[[infobox.rows]]
label = "Full dashboard"
value = "[Mean V Scorecard](scorecard.html)"
+++

Following **ASME V&V 20** and **Oberkampf & Trucano (2002)**, total comparison error decomposes as Δ = *E*<sub>1</sub> + *E*<sub>2</sub> + *E*<sub>3</sub> + *E*<sub>4</sub>. Laminate Physics keeps **Verification** (checking equations, implementations, and discretization errors *E*<sub>3</sub>, *E*<sub>4</sub> against exact solutions, MMS, DNS, 3-grid convergence, and independent codes) strictly separate from **Empirical Validation** (checking physical model accuracy *E*<sub>1</sub>, *E*<sub>2</sub> against towing-tank and wind-tunnel experiments, split into held-out blind tests vs. calibration/dev datasets).

All headline figures on this page pull directly from `validation/scorecard.json` ({{scorecard.suite_count}} recorded suites); see the generated [Mean V Scorecard](scorecard.html) for per-suite breakdowns, [[Mean V]] for the metric definition, and [[Blind vs. Calibration Split]] for dataset governance.

## 1. Verification: code, solution & cross-code (*E*<sub>3</sub>, *E*<sub>4</sub>)

- **Code Verification (*E*<sub>3</sub>):** Analytic & DNS checks, `40/40` MMS & consistency gates (`mms_consistency`), exhaustive [[Reverse-mode @grad]] FD/VJP checks, and **100%** of active kernels mapped in `validation/verification/specs.json` (enforced on every PR by `//bazel:verification_coverage_test`).
- **Solution Verification (*E*<sub>4</sub>):** Formal 3-grid spatial/temporal convergence and deterministic Roache GCI (`solution_verification` `21/21`, `vof_swirl` `1/1`, `mms_consistency` `1/1`).
- **Cross-Code Verification (*E*<sub>3</sub>):** Independent comparisons against OpenFOAM v2512, Ventus, and Capytaine—anchored by the [[Hummingbird (NACRA F18)]] campaign (`20/30` scored targets met, Mean V `0.893`). Cross-code checks are counted strictly here, never as empirical validation.

### Seven frozen strong-sense verification specs (`specs.json` v1.3.0)

| Spec ID | Category | Mathematical Benchmark | Native Runner |
|---|---|---|---|
| `H1` | Code Verif. | Analytical [[Wigley Hull]] closed-mesh `SE(3)` hydrostatics | `lamx validate run hydro_m1` |
| `H2` | Code Verif. | Scribanti (1904) box barge exact `GZ(5°–25°)` (`2.4e-16`) | `lamx validate run hydro_m1` |
| `vof_swirl` | Code Verif. | [[MARIN Dam Break & LeVeque Swirl\|LeVeque (1996)]] 3D swirling sphere (`0.41% L1`, `p = 2.03`) | `lamx validate run vof_swirl` |
| `les_tgv` | Code Verif. | 3D Taylor–Green Vortex *Re* = 1,600 vs 256<sup>3</sup> spectral DNS ([[Single-Phase LES]]) | `lamx validate run les_tgv` |
| `hulme_1982` | Code Verif. | Hulme (1982) floating hemisphere radiation (`14/14`) | `lamx validate run roll_hulme` |
| `mms_a2` | Code Verif. | InterFoam & [[HullWave]] MMS + BC/symmetry consistency (`40/40`) | `lamx validate run mms_consistency` |
| `soln_verif_a3` | Solution Verif. | Formal 3-grid convergence & deterministic Roache GCI *E*<sub>4</sub> (`21/21`) | `lamx validate run solution_verification` |

## 2. Empirical validation: 4-tier application pyramids (*E*<sub>1</sub>, *E*<sub>2</sub>)

Predictive confidence for real craft is structured into Oberkampf & Trucano's 4-tier hierarchy across three engineering applications (detailed in `validation/VV_HIERARCHY.md`):

| Tier | Scope | Applications & Key Empirical Benchmarks | Status |
|---|---|---|---|
| **Tier 1 · Unit** | Single-physics elements | Stretched 2D NACA 0012/2412 & 3D Helmbold/AMC hydrofoils (`u1_foil`, Mean V `{{scorecard.suite:u1_foil.mean_v}}`), Martin & Moyce dam break | Partial (`0°` drag met; thin-TE higher-AoA drag gap open) |
| **Tier 2 · Benchmark** | 2–3 coupled physics | NPL 4b mono & cat, Athena, Series 60, [[Wigley Hull]], [[DTMB 5415]], DARPA SUBOFF, Glasgow SWATH, [[JBC & PPTC VP1304\|VP1304]], [[MARIN Dam Break & LeVeque Swirl\|MARIN SPHERIC Test 2]], KCS, Fridsma | Strong (10 suites across all active modes) |
| **Tier 3 · Subsystem** | ≥3 coupled physics | [[JBC & PPTC VP1304\|Tokyo 2015 JBC Case 1.5a]], Catamaran + Hull Vane (`HV1–HV8`), ONRT 5613 | Strong (all 8/8 targets met; oblique waves & ventilation partial) |
| **Tier 4 · System** | Full-scale sea trials | Paired full-scale craft telemetry + directional sea-state buoy (ACE sea states archived for forcing only) | Open structural gap (`0/0`) |

## 3. Measurement specificity (*L*<sub>1</sub>–*L*<sub>5</sub>) & UQ

Global force agreement (*L*<sub>1</sub>) can mask cancelling local errors. Every empirical check is tagged from global forces (*L*<sub>1</sub>), force components (*L*<sub>2</sub>), free-surface profiles (*L*<sub>3</sub>), skin friction (*L*<sub>4</sub>), down to local stern wake velocity planes (*L*<sub>5</sub>, scored in `local_fields` with Mean V **{{scorecard.suite:local_fields.mean_v}}**), alongside 95% experimental uncertainty whiskers (*E*<sub>1</sub>) and ASME V&V 20 UQ ensembles (`uq_ensemble`, Mean V **{{scorecard.suite:uq_ensemble.mean_v}}**).

## 4. Open modeling & validation gaps (PIRT priority list)

1. **Thin-TE 2D/3D Cartesian foil drag (Tier 1 Unit):** Cartesian [[GCIBM]] drag bias on thin trailing edges causes 2D `u1_foil` sections at 48 cells/chord to miss drag targets (finer `s128` 3D AMC NACA 0009 hits `8/9`).
2. **Ventilation & cavitation buckets:** Harwood (2016) surface-piercing ventilation and PPTC SMP'15 cavitation breakdown are archived, but neither is yet modeled/scored in VOF runners.
3. **Propeller curves & powered wake:** KCS Case 2.7 outer stern wake (*L*<sub>5</sub>) is scored; promoting full VP1304 open-water curves and behind-propeller inner slipstream into `SCORECARD.md` remains open.
4. **Oblique-wave 6-DOF & steep added resistance:** Closing ONRT 5613 head/oblique RAOs, steep KCS/DSYHS Δ*C*<sub>T</sub>, and planing trim (Series 62 / USNA N15 VPMM).
5. **Expanding frozen blind hold-outs:** Wiring untouched archived series (`series64_yeh1965.json`, `dtnsrdc_cpp_4837_4739_4402.json`, `wedge_slamming_drop_tests.json`) without parameter retuning.
6. **Full-scale craft sea trials (Tier 4):** Ingesting paired open full-scale trial telemetry (speed, trim, shaft power, 6-DOF IMU + wave buoy).

## 5. Evidence by solver & benchmark

Instead of monolithic rung pages, evidence tables, videos, and caveats live directly on each solver and benchmark article:

- **Solvers:** [[Hydrostatics & Hull CAD]] · [[HullWave]] · [[Single-Phase LES]] · [[InterFoam VOF]] · [[6-DOF Seakeeping]] · [[Strip Theory & Roll Co-Design]] · [[Propellers & Self-Propulsion]]
- **Benchmarks:** [[Wigley Hull]] · [[DTMB 5415]] · [[Hummingbird (NACRA F18)]] · [[JBC & PPTC VP1304]] · [[MARIN Dam Break & LeVeque Swirl]]

## 6. Running V&V suites locally

```bash
# List all 36 native Rust V&V suites (15 fast + 21 full)
lamx validate list

# Run all fast suites with live Apple Metal GPU parity (~1.5 s)
lamx validate all --tier fast --bench-gpu

# Run formal ASME V&V 20 code & solution verification suites
lamx validate run mms_consistency
lamx validate run solution_verification

# Audit scorecard schema, blind-validation rules & SQE kernel coverage
bazel run //crates/lam-scorecard:scorecard -- check
bazel test //bazel:verification_coverage_test
```
