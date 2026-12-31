# Laminate Physics — Hydrodynamic Literature & Analytic Validation Suite

Independent physical validation reference data, deterministic fixed-grid panel meshes, recorded baseline constants, and automated verification runner ([`scripts/run_validation.py`](../scripts/run_validation.py)) supporting the Laminate v2 adoption gates (**M1**, and reference data for **M2 / V1 / S1 / U1**).

## Repository Visibility & Provenance Policy

Electric Shipwrights is a **non-commercial** open-research effort. To guarantee long-term offline reproducibility against upstream link rot, this repository preserves:
1. All **36 structured empirical & semi-analytic JSON datasets** in [`validation/literature/`](literature/CATALOG.md) (published factual towing-tank/wind-tunnel tables, semi-analytic radiation tables, analytical hull/propeller equations, and public-domain/open-licensed offset & blade tables with citations and SHA-256 provenance).
2. **61 raw open-licensed & public academic source files (55.49 MB)** across 17 dataset directories in [`validation/sources/`](sources/LICENSE_AUDIT.md) — covering CAD geometries (IGES / STEP / STL / MGF / PFF) and raw experimental data archives (DAT / CSV / XLS / XLSX / MAT / TXT / ZIP) under verified open licenses (`CC0-1.0`, `CC-BY-4.0`, `CC-BY-NC-4.0`, `MIT`, `GPL-3.0-or-later`, US Gov Public Domain) or open international CFD workshop distribution (Tokyo 2015 NMRI, SIMMAN 2008, SVA Potsdam PPTC, TU Delft Journée 1992), plus [`validation/remote_sources.json`](remote_sources.json) and [`scripts/fetch_remote_sources.py`](../scripts/fetch_remote_sources.py) for >50 MB external archives. See [`validation/sources/LICENSE_AUDIT.md`](sources/LICENSE_AUDIT.md) for the complete file-by-file license, SHA-256, and attribution manifest.

| Path | Source & Citation | Terms / Status |
|---|---|---|
| [`literature/literature_validation.json`](literature/literature_validation.json) | Kajitani et al. (1983, 17th ITTC), Molland, Wellicome & Couser (1994, Report 71), Duncan (1983, *JFM* 126), Wadlin et al. (1955, NACA Rep. 1232), Abbott & von Doenhoff (1959, NACA TR 824), Hoerner (1965), Harwood et al. (2016), and published EFD tables for DTMB 5415, KCS, JBC, DTC, and DSYHS Sysser 1/16/19/20 | Factual published data with citations |
| [`literature/athena_5365.json`](literature/athena_5365.json) | Jenkins (1984), DTNSRDC-84/024, R/V Athena Model 5365 | Factual published data with citation |
| [`literature/series64_5s.json`](literature/series64_5s.json) | Wellicome, Molland, Cic & Taunton (1999), Ship Science Report 106, Series 64 Model 5s | Factual published data with citation |
| [`literature/southampton_npl_r71.json`](literature/southampton_npl_r71.json) | Molland, Wellicome & Couser (1994), Ship Science Report 71, 10-model Southampton NPL Catamaran Series (`3b`–`6c`) | Factual published data with citation |
| [`literature/journee_1992_wigley.json`](literature/journee_1992_wigley.json) | Journée (1992, updated reprint 2003), TU Delft Ship Hydromechanics Lab Report 0909, Wigley Models I–IV head-wave motions (Tables 8 & 10), restrained wave loads (Table 6), and calm-water resistance | Factual published data + raw archive in `sources/journee_1992_wigley/` |
| [`literature/hummingbird_openfoam.json`](literature/hummingbird_openfoam.json) | Electric Shipwrights (2026), Hummingbird (NACRA F18) OpenFOAM v2512 catamaran benchmark (`electricshipwrights/CFD: hummingbird_wave_study`): 121×85 demihull offset table, calm-water fixed/free 2-DOF runs, meshed-foil calm & Ventus cross-checks, regular head-wave seakeeping ($H=0.36\text{ m}, T=2.4\text{ s}$), parametric foil/inertia/speed matrix, and isolated T-foil+strut `simpleFoam` RANS polar | Open-publication Electric Shipwrights CFD benchmark ([web](https://electricshipwrights.github.io/laminate-physics/validation.html#cross-code)) |
| [`literature/CATALOG.md`](literature/CATALOG.md) & **30 extended empirical & semi-analytic JSONs** (Pass 1 + Pass 2 + Propellers/CPPs + AMC hydrofoil + seakeeping/radiation/sea-state: `dsyhs_yachts` incl. 702 Walker 2024 runs, `t2015_kcs_seakeeping`, `t2015_onrt_5613`, `t2015_jbc_wave_wake`, `series60_cb060`, `s175_container_ship`, `s175_modern_extreme_waves`, `wigley_kajitani_extended`, `fridsma_planing_series`, `usna_n15_stepped_planing`, `darpa_suboff`, `athena_5365_compendium_2007`, `series64_yeh1965`, `wadlin_1955_naca1232`, `glasgow_swath_chun1988`, `naca0012_ladson_tmr`, `mcalister_1991_naca0015_wing`, `molland_turnock_naca0020_rudder`, `harwood_2016_ventilation`, `zarruk_2014_amc_naca0009`, `catamaran_hull_vane_2026`, `dtmb_series62_4667`, `wedge_slamming_drop_tests`, `dtmb5415_roll_decay_pmm`, `pptc_vp1304_propeller`, `dtnsrdc_cpp_4837_4739_4402`, `wageningen_b_series`, `hulme_1982_hemisphere`, `dsyhs_raw_added_resistance`, `ace_full_scale_sea_state`) | Primary towing-tank / wind-tunnel / water-tunnel / drop-test EFD tables, semi-analytic radiation tables, analytical equations, open-licensed offset & blade tables, and pinned SHA-256 provenance covering ships, yachts, SWATHs, planing hulls, slamming wedges, 3D wings/hydrofoils, rudders, 6-DOF roll decay, PMM maneuvering, sea states, and marine / controllable-pitch propellers | Factual published data, public-domain reports & open datasets with citations & SHA-256 provenance |
| [`sources/`](sources/LICENSE_AUDIT.md) (61 files, 55.49 MB across 17 populated datasets) | Raw upstream CAD models (IGES / STEP / STL / MGF / PFF) and raw experimental data archives (DAT / CSV / XLS / XLSX / MAT / TXT / ZIP) for KCS, JBC, ONRT 5613, DTMB 5415, KVLCC2, DTC, S-175 (ShipX MGF + Modern S-175 extreme-wave logbook), ACE Southern Ocean sea states, DSYHS (61 IGES + 702 Walker runs + 308 UCI runs + RAW coefficients), USNA N15, Catamaran Hull Vane, Journée 1992, Zenodo 25274158 Wigley/S60, NASA TMR NACA 0012, SVA Potsdam PPTC VP1304, and MIT Wageningen B-Series | Verified open licenses (`CC0`, `CC-BY-4.0`, `CC-BY-NC-4.0`, `MIT`, `GPL-3.0`, US Gov PD) & open workshop benchmarks — see [`sources/LICENSE_AUDIT.md`](sources/LICENSE_AUDIT.md) |
| [`meshes/wigley_thin_michell.json`](meshes/wigley_thin_michell.json) | Analytical Wigley parabolic hull ($L=10\text{ m}, B/L=0.02, T=0.625\text{ m}$, `48×14` cosine grid, 672 panels) | Generated via [`scripts/gen_validation_meshes.py`](../scripts/gen_validation_meshes.py) |
| [`meshes/wigley_kajitani.json`](meshes/wigley_kajitani.json) | Analytical Standard Wigley hull ($L=2.5\text{ m}, L/B=10, B/T=1.6$, `36×12`, 432 panels) | Generated via [`scripts/gen_validation_meshes.py`](../scripts/gen_validation_meshes.py) |
| [`meshes/wigley_catamaran.json`](meshes/wigley_catamaran.json) | Analytical Wigley Catamaran ($L=1.8\text{ m}$, `mono` + $S/L \in \{0.2, 0.3, 0.4\}$, `28×8`) | Generated via [`scripts/gen_validation_meshes.py`](../scripts/gen_validation_meshes.py) |
| [`meshes/npl4b_catamaran.json`](meshes/npl4b_catamaran.json) | Digitized Southampton NPL Model 4b ($L=1.6\text{ m}$, `mono` + $S/L \in \{0.2, 0.3, 0.4, 0.5\}$, `28×9` + transom cap) | Generated from `southampton_npl_r71.json` |
| [`meshes/hummingbird_catamaran.json`](meshes/hummingbird_catamaran.json) | Hummingbird (NACRA F18) Catamaran ($L=5.488\text{ m}, S=2.211\text{ m}$, `mono` + `cat`, `36×10` + transom cap) | Generated from `hummingbird_openfoam.json` |
| [`baselines.json`](baselines.json) | Recorded static solver baselines & roadmap gate thresholds (**G2, G4, M1**, plus **M2/V1/S1/U1/HB** targets) | Static reference constants |

**Explicitly excluded from this repository:**
- Unlicensed / all-rights-reserved third-party repositories (e.g. `S60_reference.igs` without a license), paywalled/on-request journal/tank datasets (see `CATALOG.md` §4 & `sources/LICENSE_AUDIT.md` §4), copyrighted paper/thesis PDFs, oversized raw files (> 50 MB) or CFD field dumps, and private craft design geometries.
- Baked binary SDF bricks (`validation/bricks/`, gitignored) — reproducible offline directly from `validation/literature/` and `validation/sources/` via [`scripts/bake_reference_bricks.py`](../scripts/bake_reference_bricks.py) and [`scripts/bake_cad_bricks.py`](../scripts/bake_cad_bricks.py) (see [`bricks/README.md`](bricks/README.md)).

---

## Verification vs. Validation Taxonomy

Following **Oberkampf & Trucano (2002)** (*Verification and Validation in Computational Fluid Dynamics*, SAND2002-0529 / AIAA G-077-1998), the observable validation comparison error between experiment and discrete simulation decomposes into four components:

$$\Delta_{\text{val}} = u_{\text{exp}} - u_{\text{discrete}} = \underbrace{(u_{\text{exp}} - u_{\text{nature}})}_{E_1:\text{ experimental}} + \underbrace{(u_{\text{nature}} - u_{\text{exact}})}_{E_2:\text{ physical model}} + \underbrace{(u_{\text{exact}} - u_{h,\tau\to 0})}_{E_3:\text{ discrete formulation}} + \underbrace{(u_{h,\tau\to 0} - u_{h,\tau,I,C})}_{E_4:\text{ solution \& code}}$$

Every suite and check in `scripts/scorecard_suites.py` is classified into one of three categories:

1. **Code Verification (`code_verification`)** — *"Are we solving the equations right?"* Bounds $E_3$ and code-side $E_4$ (bugs, boundary conditions, C99/Metal parity, `@grad`/FD parity) against exact analytical solutions, spectral DNS, manufactured solutions, conservation invariants, and **cross-code comparisons** (OpenFOAM v2512, Capytaine, strip theory, Chine port baselines). Cross-code comparisons test implementation consistency and are always verification, never empirical validation.
2. **Solution Verification (`solution_verification`)** — Quantifies acknowledged numerical error $E_4$ on specific calculations (spatial/temporal grid refinement, observed convergence order $\tilde{p}$, Richardson/GCI bounds, iterative residual sensitivity, domain-size sensitivity).
3. **Empirical Validation (`empirical_validation`)** — *"Are we solving the right equations?"* Compares verified numerical solutions against **physical experiments only** (towing tank, water/wind tunnel, drop test, full-scale trials) to assess physical model fidelity ($E_2$) relative to experimental uncertainty ($E_1$).

Regression bounds enforced by runner exit codes and `[PASS]`/`[FAIL]` log lines measure **code stability** against recorded baselines; accuracy targets in [`baselines.json`](baselines.json) (`future_phase_gates`, `scorecard_targets`) are **qualification goals** for engineering accuracy and are tracked separately in [`SCORECARD.md`](SCORECARD.md).

### Application-Driven 4-Tier Validation Hierarchies & PIRT Tables

While the web hub organizes benchmarks by solver capability (6 rungs), **predictive confidence** for engineering applications requires an application-driven **4-tier Validation Hierarchy** (*1. Unit Problems → 2. Benchmark Cases → 3. Subsystem Cases → 4. Complete System*) paired with **Phenomena Identification and Ranking Tables (PIRT)** (Oberkampf & Trucano 2002, §2.4, §4.2, Figs. 4 & 8–9). See [`VV_HIERARCHY.md`](VV_HIERARCHY.md) for:

- Three application-driven validation pyramids (**High-Speed Foiling / Semi-Foiling Multihull**, **Displacement / Planing Monohull**, and **Self-Propelled Marine Vessel**).
- Complete mapping of all **36** literature datasets ([`literature/CATALOG.md`](literature/CATALOG.md)) and all **6 rungs** to tiers (`unit`, `benchmark`, `subsystem`, `system`), tagged directly in `scripts/scorecard_suites.py` and summarized by tier in [`SCORECARD.md`](SCORECARD.md).
- Per-application PIRT tables ranking coupled physical phenomena by predictive importance vs. current validation coverage to prioritize high-leverage validation gaps.

### Calibration vs. Blind Validation Independence

Following Oberkampf & Trucano (2002, §4.1.2, §4.3 Guideline 4, §4.6), **calibration is not validation**: tuning closure constants, wall-function caps, GCIBM smoothing width ($\epsilon_{\text{sdf}}$), or transom ventilation thresholds against an experiment and reporting agreement on that same dataset overstates predictive confidence for unseen designs.

- Every dataset in `validation/literature/` and every empirical suite/check in `scripts/scorecard_suites.py` is classified in [`CALIBRATION_MANIFEST.json`](CALIBRATION_MANIFEST.json) and [`CALIBRATION_MANIFEST.md`](CALIBRATION_MANIFEST.md) as **`calibration_dev`** (used during solver/closure development) or **`blind_validation`** (frozen-parameter held-out benchmark).
- **Contributor rule:** No solver constant or closure switch may be tuned against a `blind_validation` case. If a held-out case is ever used for tuning, it must be permanently reclassified to `calibration_dev` in `CALIBRATION_MANIFEST.json`, `CALIBRATION_MANIFEST.md`, and `scripts/scorecard_suites.py` in the same PR (audited by `python3 scripts/scorecard.py check`).
- [`SCORECARD.md`](SCORECARD.md) reports `Blind validation (held-out)` separately from `Calibration / dev` per solver and overall, and [`CALIBRATION_MANIFEST.md`](CALIBRATION_MANIFEST.md) maintains the provenance ledger of all empirically calibrated model constants across active `.lam`/`.lay` solvers.

### Measurement Specificity Ladder (`L1`–`L5`) & Local Surface / Flow-Field Validation

Following Oberkampf & Trucano (2002, §4.3 Guideline 5, pp. 72–73), integration is a strong smoothing operator: global force agreement ($C_T, C_L, C_D$) can mask compensating local errors (e.g., over-predicted pressure/form drag canceling under-predicted skin friction). Every empirical validation check in `scripts/scorecard_suites.py` is tagged with its measurement specificity level and summarized per solver in [`SCORECARD.md`](SCORECARD.md):

| Level | Tag | Response Quantities | Examples in `SCORECARD.md` |
|---|---|---|---|
| **L1** | `L1_global` | Globally integrated forces, moments, hydrostatics & 6-DOF RAOs | Hull $C_T$, sinkage/trim, heave/pitch RAOs, roll period |
| **L2** | `L2_component` | Component / appendage forces, spanwise section loads & pressure-vs-friction drag splits | Foil/rudder polars, JBC propeller $K_T$, McAlister spanwise $c_l(y/s)$, $C_{D,p}$ vs. $C_{D,v}$ splits |
| **L3** | `L3_surface_or_wave` | Local surface pressure $C_p(x)$, hull wave profiles $\zeta(x)$, wave probes (`H1–H4`) & impact pressure gauges (`P1–P8`) | Kajitani Wigley & JBC Case 1.3a wave profiles, SUBOFF Table 13 $C_p$, NASA TMR Ladson NACA 0012 $C_p$, MARIN SPHERIC `H2/H4/P1` |
| **L4** | `L4_wall_shear` | Local surface shear stress / skin-friction distributions $C_f(x)$ | DARPA SUBOFF Table 13 axial skin-friction taps `hp5–hp17` (`scripts/validate_local_fields.py`) |
| **L5** | `L5_flow_field` | Local 3D flow-field velocity & stern wake distributions $(u, v, w)$ | Tokyo 2015 KCS Case 2.7 propeller-plane outer hull stern wake $u/U_0(y, z)$ (`scripts/validate_local_fields.py`) |

### Experimental Uncertainty ($E_1$) & Input UQ Ensembles (`scripts/vv_uq_ensemble.py`)

Following Oberkampf & Trucano (2002, §§2.2.3, 4.4–4.7) and ASME V&V 20-2009, comparing a single deterministic simulation value against a single point measurement without uncertainty intervals cannot distinguish genuine physical model error ($E_2$) from experimental scatter ($E_1$) or uncertain test inputs:

- **Structured $E_1$ metadata:** Eleven flagship EFD datasets in `validation/literature/` (`t2015_kcs_seakeeping`, `t2015_jbc_wave_wake`, `t2015_onrt_5613`, `dtmb5415_roll_decay_pmm`, `journee_1992_wigley`, `southampton_npl_r71`, `zarruk_2014_amc_naca0009`, `naca0012_ladson_tmr`, `pptc_vp1304_propeller`, `athena_5365_compendium_2007`, `wigley_kajitani_extended`) include a schema-validated `experimental_uncertainty` block (`schema: 1`, `confidence_level: 0.95`, per-quantity `random_{rel,abs}`, `bias_{rel,abs}`, `combined_{rel,abs}`, `n_replicates`, `source_note`), audited on every PR by `python3 scripts/scorecard.py check` and `scripts/test_vv_uq_ensemble.py`.
- **LHS + `@grad` input UQ runner:** [`scripts/vv_uq_ensemble.py`](../scripts/vv_uq_ensemble.py) (registered as scorecard suite `uq_ensemble`) propagates stratified Latin Hypercube Sampling (LHS) ensembles on Metal GPU / C99 and computes exact reverse-mode `@grad` sensitivity rankings (variance shares $S_i$ cross-checked against central FD and paired with nonlinear LHS Spearman $\rho_S$) on Tokyo 2015 JBC Case 1.5a self-propulsion (`lam_hullwave/self_propulsion.lay`) and Journée (1992) Wigley IV head waves (`lam_seakeeping/seakeeping_strip.lay`), reporting $U_{\text{val}} = \sqrt{U_{\text{input}}^2 + U_{E1}^2 + U_{E4}^2}$ alongside `E1 (±)` and `UQ (±)` columns in [`SCORECARD.md`](SCORECARD.md) and interactive error whiskers in [`docs/validation/validation-charts.js`](../docs/validation/validation-charts.js).

```bash
python3 scripts/vv_uq_ensemble.py --backend metal --samples 64   # Apple Silicon Metal GPU + @grad sensitivity ranking
python3 scripts/vv_uq_ensemble.py --backend c --samples 64       # C99 fallback (Linux / headless CI)
```

### Continuous Validation Metrics ($V \in [0, 1]$) vs. Qualification Gates (`scripts/vv_metrics.py`)

Following Oberkampf & Trucano (2002, §§4.6–4.7, Eq. 16/18/22 & §5 p. 91), **validation is an estimation problem, not a binary pass/fail test**:

- **Continuous metric library ([`scripts/vv_metrics.py`](../scripts/vv_metrics.py)):** Pure-stdlib implementation of Oberkampf & Trucano's non-canceling continuous validation metrics $V \in [0, 1]$ ($V = 1$ exact agreement, $V \to 0$ large discrepancy):
  - **Eq. (16)** discrete average (`metric_discrete`), **Eq. (18)** non-uniform curve integral (`metric_curve`) with zero-crossing guarded normalization (`curve_scales`), **Eq. (22)** finite-sample Student-$t$ confidence metric (`metric_student_t`, strictly separating deterministic $E_4$ from experimental random variance and correlated bias $E_1$), nondeterministic ensemble expectation (`metric_nondeterministic`), and a phase-invariant **frequency-domain spectral/modal metric** (`spectral_validation_metric`, `rao_curve_validation_metric`) for periodic and irregular wave/seakeeping flows.
- **Scorecard separation & `(E4, E1, V)` tuple:** [`scorecard.py`](../scripts/scorecard.py) stores continuous `v_metric` on every measured-vs-reference check and `validation_metrics` `(E4, E1, V)` per suite in `validation/scorecard.json`, explicitly separating continuous validation agreement ($V$) from binary **Qualification Gates** (`baselines.json` `future_phase_gates` / `scorecard_targets`). `python3 scripts/scorecard.py diff` reports changes in both per-check and per-suite $V$ even when no binary gate flips.

### Verification SQE & Test Hygiene (Regression vs. Algorithm Verification)

Following Oberkampf & Trucano (2002, §3.4.1–3.4.3), this repository separates **three distinct test roles** so fast regression checks are never mistaken for formal algorithm verification or empirical validation:

| Test Role | Purpose | Primary Mechanisms | Command |
|---|---|---|---|
| **Regression Stability** (`regression_stability`) | Detect unintended numerical drift, NaN/fault regressions, build/guide desync, or C99/VM/Metal parity breaks quickly on every PR | Golden `problems*.json` fixtures, `bazel/check_*` SQE audits, `scripts/test_*.py` unit tests, `@grad` FD/VJP parity, stability suites (`high_speed_cfl`) | `bazel test --config=regression //...` and `bazel test //bazel:verification_coverage_test` |
| **Algorithm Verification** (`algorithm_verification`) | Prove discrete mathematical correctness ($E_3$) and quantify discretization/iterative error ($E_4$): exact analytic benchmarks, MMS observed order $\tilde{p}$, 3-grid Roache GCI, spectral DNS, cross-code checks | Frozen strong-sense specs in [`validation/verification/specs.json`](verification/specs.json) (`README`: [`validation/verification/README.md`](verification/README.md)) and `VV_CODE` / `VV_SOLUTION` suites | `python3 scripts/scorecard.py list --role algorithm_verification` |
| **Empirical Validation** (`empirical_validation`) | Assess physical model fidelity ($E_2$) against physical experiments ($E_1$) | `VV_VALIDATION` suites scored against `validation/literature/*.json` in [`SCORECARD.md`](SCORECARD.md) | `python3 scripts/scorecard.py list --role empirical_validation` |

Automated SQE coverage across all active `.lay` kernels, `@grad` CI targets, active solver pipeline option combinations, and frozen strong-sense verification specs is audited on every PR by [`crates/lam-devtools/src/verification_coverage.rs`](../crates/lam-devtools/src/verification_coverage.rs):

```bash
bazel run //crates/lam-devtools:check_verification_coverage -- --report   # full active-kernel, @grad, pipeline & spec coverage matrix
bazel test //bazel:verification_coverage_test                             # CI SQE gate (fails on unlisted uncovered active kernels or broken specs)
```

---

## Scorecard

[`SCORECARD.md`](SCORECARD.md) is the measured-versus-reference state of every active solver, split into **Verification (Code & Solution Verification)** and **Empirical Validation (Physical Experiments)**: which suites ran, which accuracy targets are met, and the misses ranked by size. It is generated from recorded runs and is never edited by hand. Where a hand-written table further down this page or under `docs/` disagrees with it, the scorecard is the current measurement. For the dedicated 3D water-tunnel & viscous hydrofoil comparison study (`U1_urans_foil` & Zarruk et al. 2014 AMC NACA 0009 vs. body-fitted OpenFOAM `k-ω SST`), see [`HYDROFOIL_VALIDATION_REPORT.md`](HYDROFOIL_VALIDATION_REPORT.md).

```bash
python3 scripts/scorecard.py all                 # run every suite, score, render (about 8 h on an M4 Max, 3 h of it `hullwave_seakeeping`; needs Apple Metal and the baked bricks)
python3 scripts/scorecard.py all --stale         # only the suites whose inputs changed since they were measured
python3 scripts/scorecard.py all --tier fast     # the suites that need no GPU
python3 scripts/scorecard.py all --only journee  # one suite (ids: `python3 scripts/scorecard.py list`)
python3 scripts/scorecard.py all --runner auto   # use native Rust `lamx validate` automatically for the 10 scorecard-backed suites (or `--runner rust` to require `lamx`)
python3 scripts/scorecard.py list --vv solution_verification   # filter suites by Oberkampf & Trucano V&V category (`code_verification`, `solution_verification`, `empirical_validation`)
python3 scripts/scorecard.py list --role algorithm_verification # filter suites by SQE test role (`algorithm_verification`, `regression_stability`, `empirical_validation`)
python3 scripts/scorecard.py stale               # what is out of date, and why
python3 scripts/scorecard.py diff OLD.json       # checks that moved or flipped against an earlier validation/scorecard.json
python3 scripts/scorecard.py rescan              # re-read pass / fail lines from the kept logs after changing the log scraper
git add $(python3 scripts/scorecard.py files)    # stage a refreshed scorecard: the two generated files, the run records, the result files
python3 scripts/scorecard.py check               # CI: registry complete; scorecard.json and SCORECARD.md match the recorded runs

# Native Rust validation CLI (`crates/lam-validate`, `lamx validate`): 11 ported suites (10 scorecard + hydro_m1)
# (`strip`, `self_propulsion`, `hullwave_grad`, `hullwave_vlm_grad`, `hull_cad`, `prop_cad`, `hydro_m1`)
bazel build --compilation_mode=opt //crates/lamx:lamx
bazel-bin/crates/lamx/lamx validate list
bazel-bin/crates/lamx/lamx validate run hydro_m1
bazel-bin/crates/lamx/lamx validate all
```

- **Suites** are declared in [`scripts/scorecard_suites.py`](../scripts/scorecard_suites.py): the runner, its arguments, the bricks it needs, optional native Rust `lamx validate` suite ID (`rust_suite`), V&V category/tier/role tags, and a function that turns its result JSON into checks. Every `scripts/validate_*.py` and `scripts/run_*.py` must be a suite or be listed in `EXCLUDED` with a reason, so a new runner cannot be left out silently. Runners for the archived solvers are excluded.
- **`run`** is the only command that executes a solver. For each suite it records the exit code, wall time, commit, compiler pin, a hash of the suite's inputs, and the `[PASS]` / `[FAIL]` lines of the log in `validation/results/scorecard/runs/`. A runner that takes `--json-out` writes to `validation/results/scorecard/raw/`; the others keep writing their own result file (for example `lam_seakeeping/seakeeping_results.json`), whose hash is recorded.
- **Committing a run.** `scorecard.py files` lists what a refreshed scorecard consists of. Runners also rewrite a few tracked files it does not use (the version stamp in `lam_vof/generated_vof3d_pipeline.metal`, timing figures in `docs/self_propulsion_lamp.svg` and `validation/results/lamp_prop_cad_sdf_bake_bench.json`); discard those with `git checkout --` unless you mean to update them.
- **`score`** and **`render`** read only those recorded files, so they and `check` run on any machine. A result file that no longer matches its recorded hash is refused: re-run the suite through `scorecard.py run` instead of calling the runner directly.
- **Targets** are accuracy goals, not regression bounds. They come from `future_phase_gates` in [`baselines.json`](baselines.json), and from `scorecard_targets` there for quantities with no gate of their own. Missing a target never fails a runner. Regression bounds stay where they were, enforced by each runner and visible in the scorecard as its exit status and log lines.
- **Stale** means the content of a suite's inputs has changed since it was measured: its solver `.lam` / `.lay` sources, the runner and every script it imports, the compiler pin, the literature files it names, and the `baselines.json` sections it reads. The scorecard keeps showing the last measurement until the suite is re-run.
- **Closures.** The hull-drag runners report every case with SA, Vreman LES, k-ω SST, and k-ω SST with geometric PLIC side by side, so the pipeline `AGENTS.md` prefers is measured next to the ones it replaced.

## Running the Validation Suite

Each runner can also be called on its own:

```bash
# Active Phase 1 (M1) validation (`hydro` default) on both 64-bit C99 oracle and live Apple Silicon Metal GPU
python3 scripts/run_validation.py

# 64-bit C99 oracle only (e.g., headless/Linux CI)
python3 scripts/run_validation.py --backend c

# Run targeted active subset (`hydro`); opt into archived `analytic,kochin,ad` via `--include-archived`
python3 scripts/run_validation.py --only hydro
python3 scripts/run_validation.py --include-archived

# Formal Code Verification (A2: MMS for `interfoam` & `hullwave` + BC/symmetry/domain/shift consistency, 40/40 targets)
python3 scripts/validate_mms_and_consistency.py --backend c

# Formal 3-Grid Solution Verification (A3: observed order p~, Roache GCI E4, iterative & temporal sensitivity, 21/21 targets)
python3 scripts/validate_solution_verification.py --backend c

# Multi-fidelity HullWave -> Stage-2 stretched VOF warm-start & cross-fidelity comparison (Metal GPU)
python3 scripts/multifidelity_hull.py --cases wigley4,npl4b
python3 scripts/multifidelity_hull.py --cases wigley4 --waves

# Score six recorded result files (VOF, LES, interfoam, seakeeping, Journée EFD) against `future_phase_gates`.
# The scorecard includes these targets; this prints them on their own. Runs no solver.
# Exit codes: 1 if any target is missed, 2 if results cannot be read, 0 if all targets are met
python3 scripts/check_validation_targets.py

# Journée (1992, DUT Report 0909) Wigley Model IV (a2 = 0.2) deep-water head-wave EFD validation (`S1_seakeeping`, Metal GPU)
python3 scripts/validate_seakeeping_journee.py --strict
python3 scripts/validate_seakeeping_journee.py --grid coarse  # fast 5 cm smoke preset

# U1_urans_foil viscous hydrofoil EFD validation (Metal GPU: 2D NACA 0012/2412, 3D Helmbold AR=4/6, 3D AMC NACA 0009 water-tunnel foil, 2D free-surface PPW/Wadlin)
python3 scripts/validate_viscous_hydrofoil.py --strict
python3 scripts/validate_viscous_hydrofoil.py --fine --strict  # adds c=96 2D and finer-grid AMC convergence runs

# Rectilinear stretched-grid k-ω SST + 3D Geometric MYC-PLIC parity, hydrostatics, DARPA SUBOFF (230k) & deep-water Series 62 (Metal GPU)
python3 scripts/validate_stretched_grid.py --backend both
python3 scripts/validate_literature_viscous.py --only interfoam
python3 scripts/validate_literature_pass2.py --only swath,drift_roll

# Hummingbird (NACRA F18) OpenFOAM v2512 cross-code benchmark (active suites: `HB-1`, `HB-3b`, `HB-5`, `HB-7`, `HB-8`, `HB-9`)
# Requires baked brick `validation/bricks/hummingbird` (`python3 scripts/bake_reference_bricks.py --only hummingbird`) for HB-3b..HB-8
python3 scripts/validate_hummingbird.py                        # HB-1 only (C99 `hydro_mesh_eval`, default subset)
python3 scripts/validate_hummingbird.py --all --backend metal  # all active suites: hydro, hullwave, interfoam, seakeeping, parametric, foil_polar
python3 scripts/validate_hummingbird.py --only parametric --backend metal  # HB-8 only (~46 s cached GPU)
python3 scripts/validate_hummingbird.py --all --include-archived --backend metal  # also include archived HB-2/3/4/6 (`kochin,rankine,wave_ib,trim2dof`)

# Regenerate the 5 fixed-grid validation meshes deterministically
python3 scripts/gen_validation_meshes.py
```

---

## Phase 1 (M1) Verification Scorecard (`scripts/run_validation.py`, `lamx validate run hydro_m1`)

Measured with Laminate v2 (`lam` C99 64-bit oracle + Apple Silicon Metal `df64`/`f32`, strict `MTLMathModeSafe`). Active M1 defaults to `hydro` (following PR #256's replacement of legacy 8-vertex `m1_hull_hydro_bml` with exact closed-mesh `SE(3)` `hydro_mesh_eval` / `hydro_mesh_gz_curve` and archiving of `lam_kochin`, `lam_ad`, and `lam_froude`; historical `A1–A4`, `K1–K4`, and `AD1` results are preserved under **Archived Solvers** below):

| ID | Benchmark | Reference Type | Kernels | Accuracy / Gate Check (C99) | Metal vs C99 Parity (G2) |
|---|---|---|---|---|---|
| **H1** | Analytical Wigley closed-mesh `SE(3)` hydrostatics ($V, z_{CB}, A_{wp}, BM_T, BM_L$, `81×24` / `40×16` closed `MeshTri`) | Independent exact (smooth analytical) | `hydro_mesh_eval` (`lam_hydro/hydrostatics.lay`) | Within `0.06%` on $V$, `0.015%` on $z_{CB}$, `0.033%` on $BM_L$, `0.016%` on $A_{wp}$ vs exact smooth Wigley (zero 8-vertex truncation) | `< 1e-12` (`df64`) |
| **H2** | Scribanti (1904) wall-sided box barge ($V, z_{CB}, BM_T, BM_L, GZ(5^\circ\text{–}25^\circ)$) | Independent exact | `hydro_mesh_eval`, `hydro_mesh_gz_curve` | `0.00` (`hydro_mesh_eval`); `2.4e-16` (`hydro_mesh_gz_curve` GZ, gate `< 1e-4`) | `< 1e-12` (`df64`) |
| **H3** | Southampton NPL 10-model series (`3b`–`6c`) $C_B$ & slenderness | Independent literature (Report 71) | `hydro_mesh_eval` | `0.045%` ($C_B$, gate `< 4%`), `0.30%` ($L/\nabla^{1/3}$, gate `< 1.5%`) | `df64` |

---

## Hummingbird (NACRA F18) OpenFOAM v2512 Cross-Code Verification Benchmark (`scripts/validate_hummingbird.py`, [web](https://electricshipwrights.github.io/laminate-physics/validation.html#cross-code))

Cross-code CFD verification benchmark (classified under `code_verification` in `SCORECARD.md`, not empirical validation) extracted from Electric Shipwrights' open Hummingbird (NACRA F18) catamaran study (`validation/literature/hummingbird_openfoam.json`: $L=5.488\text{ m}$, $B_{\text{demi}}=0.370\text{ m}$, $T=0.241\text{ m}$, spacing $S=2.211\text{ m}$, mass $520.2\text{ kg}$ at $\rho=1025\text{ kg/m}^3$, $U=6.0\text{ m/s}$, $F_n=0.818$). Primary calm-water bare-hull reference: OpenFOAM v2512 `interFoam` (`kOmegaSST`, 2.83M cells, 3 inflation layers, $y^+\approx 26$), `w6_m2` fixed attitude (`Fx = 374.79 N` = `145.51 N` pressure + `229.28 N` viscous, `Fz_dyn = -565.2 N`), plus free 2-DOF calm trim (`w6_free`, `w6_lcg2589`, `w6_fwd_T400`), meshed foil+strut calm (`wv_aft_z12_T630`), regular head-wave seakeeping ($H=0.36\text{ m}, T=2.4\text{ s}$, bare `wv_fwd_waves` + foil-stabilized + Ventus meshed cross-check + parametric foil/inertia/speed matrix), and isolated T-foil+strut `simpleFoam` RANS polars.

### Active Solver Suite (`--all --backend metal`)

| ID | Solver / Benchmark | OpenFOAM v2512 Reference | Laminate Measured Result | Solve Time (cached, Apple Metal / C99) | Status |
|---|---|---|---|---|---|
| **HB-1** | `lam_hydro` (`hydro_mesh_eval`, full closed `MeshTri` from 121×85 offsets) | $V_{\text{demi}}=0.2536\text{ m}^3$ (`520.2 kg`), $\text{LCB}=2.8091\text{ m}$, $BM_L=11.78\text{ m}$ | $V_{\text{demi}}=0.2536\text{ m}^3$ (**`0.00%`**), $\text{LCB}=2.809\text{ m}$ (**`0.00%`**), $BM_L=11.78\text{ m}$ (**`0.01%`**) | `< 5 ms` | **PASS** |
| **HB-3b** | `lam_hullwave` (3D nonlinear catamaran tunnel, fixed `w6_m2` & 3 free 2-DOF trims at $6\text{ m/s}$) | $V_{\text{cat}}=0.5072\text{ m}^3$; `w6_m2` `374.8 N`; free 2-DOF `395.5 / 412.1 / 409.9 N` (`+1.36° / +0.17° / +0.19°`) | $V_{\text{cat}}=0.5072\text{ m}^3$ (**`0.00%`**); free 2-DOF drag **`428.0 N (+8.2%)`**, **`435.6 N (+5.7%)`**, **`437.1 N (+6.6%)`** (`3/3` within `±15%`), trim within **`0.20°–0.24°`**; fixed `w6_m2` `434.5 N (+15.9%)` | `~6 s/case` (Metal GPU) | **PASS** |
| **HB-5** | `lam_interfoam` (sharp GCIBM `if0_sdf`..`if6_sdf`, Metal GPU, `140×36×30`, `dx=8 cm`, 360 st) | `w6_m2`: buoyancy `2487.8 N` ($\rho=1000$); $F_x=374.79\text{ N}$ (`CT=3.399e-3`) | Rest buoyancy **`2,503 N` (`+0.60%`)**; **SA**: **`369.8–370.4 N` (`-1.3%..-1.2%`)**; **LES**: **`368.2–368.5 N` (`-1.8%..-1.7%`)**; **k-ω SST**: **`367.8 N` (`-1.9%`)** (`dVol = 0.40%–0.41%`) | **`~0.85 s`** GPU (`2.35–2.41 ms/st`, `4.3–4.8 s` wall, `63–64 MCUPS`) | **PASS** |
| **HB-7** | `lam_seakeeping` (`sk0_sdf_two_level_craft`..`sk6`, Metal GPU, `176×32×36`, `dx=10 cm`, 2-DOF calm + regular head waves $H=0.36\text{ m}, T=2.4\text{ s}$) | `w6_free` (`+1.36°`); `wv_fwd_waves` (2.83M, ~11.2 h on 96 ranks): heave `406 mm` (`RAO 1.128`), pitch `11.81°` (`RAO 0.820`), $a_z$ `0.632 g`, $\Delta F_x$ `+316 N`; `wv_foil_waves`: pitch `3.28°` (`-72%`), mean `-0.26°` | Calm `w6_free`: `+1.24°`; **Bare waves**: heave **`383 mm` (`RAO 1.063`, `-5.8%`)**, pitch **`11.92°` (`RAO 0.827`, `+1.0%`)**, $a_z$ **`0.624 g` (`-1.3%`)**, $\Delta F_x$ **`+246 N` (`-22.2%`, gate `25%`)**; **Foil waves**: pitch **`3.93°` (`-67%`)**, mean **`-0.17°`**, $a_z$ **`0.510 g`** | **`~2.6 s`** calm / **`5.16–5.50 s`** per 8 s wave run (`59–63 MCUPS`, **~7,500× faster** wall-clock vs 96-rank fine OF, **~8,900×** vs Ventus H100) | **PASS** |
| **HB-8** | `lam_seakeeping` parametric design sweep (6 calm foil LCG runs + all 8 OpenFOAM parametric head-wave runs: foil scale, $k_{yy}$, foil lever arm, $10\text{ m/s}$) | Calm `×1.25` slope `2.68°/m`; 8 head-wave runs (~26.4 h on 96 ranks): pax $a_z$ `0.28–0.54 g`, peak foil up `2,162–4,533 N`, $k_{yy}=0.86$ worsens aft pax `0.36→0.41 g` | **Calm foil**: `×1.25` pitch err **`0.022°–0.097°`**, slope **`2.86°/m` (`+6.4%`)**; **8 wave runs**: all 24 CoM/fwd/aft pax RMS within **`0.00–0.05 g`** (aft pax `0.40→0.46 g` on $k_{yy}=0.86$, `0.38/0.38/0.37 g` vs `0.37` at $10\text{ m/s}$ on `U10_l065`), peak foil lift within **`-0.5%` to `+14.4%`** (`+12.1%` baseline) | **`~2.6 s`** per $6\text{ m/s}$ calm run + **`~46 s`** (all 8 wave runs, `47–64 MCUPS`, **~2,000× faster** than 8× 3.3 h OpenFOAM) | **PASS** |
| **HB-9** | Isolated 3D T-foil + strut polar (`lam_interfoam` post-#200 sharp-GCIBM `if5_sdf_vel_correct` LES & SA on fixed `0.90×1.08×0.72 m` box: `8 mm` `112×136×90` default, `5 mm` `5.60M` preset; plus `lam_les` Vreman LBM `6 mm` diagnostic) | `simpleFoam` 5-angle polar (`-5°..+5°`, $Re_c=1.15\times 10^6$): design `+0.705°` lift `648.6 N` (tripped `632.4 N`), total drag `69.5 N`, lift slope `484.3 N/deg` | **Sharp-GCIBM FVM (`8 mm` default):** `z=0` lift slope **`480.8 N/deg` (`99.3%`) SA** / **`452.4 N/deg` (`93.4%`) LES** and `z=0` design lift **`+702.7 N` (`+8.3%`) SA** / **`+698.4 N` (`+7.7%`) LES** (`hummingbird.json`); **`4/4` vertical grid shifts pass** in `[340, 550]` N/deg; PR #200 4-shift `z=0..0.75 dx` span `285 N` LES (`+714..+1,000 N`) / `255 N` SA (`+718..+973 N`), mean drag `137.4 / 139.9 N` (`~2×` OF on uniform 8 mm); **`5 mm` preset:** shift span drops to **`117 N` LES / `103 N` SA**, drag `84.7..109.3 N`; **LBM Vreman-LES `6 mm`** diag: `140.1 N/deg` (`29%`) | **`3.6–3.7 s`** GPU/angle FVM `8 mm` (`134–136 MCUPS`) / **`~5.9 s`** GPU/angle LBM (`~1,260 MLUPS`) | **PASS** (`4/4` shifts & slope gate) |

### Archived Hummingbird Cross-Checks (`--include-archived` only; superseded by `HB-3b`)

| ID | Archived Solver | OpenFOAM v2512 Reference | Historical Measured Result | Status |
|---|---|---|---|---|
| **HB-2** | `lam_kochin` *(archived)* (`k1` + `k4`, `730` cat panels, $6\text{ m/s}$) | `w6_m2`: $F_{x,p}=145.51\text{ N}$, $F_x=374.79\text{ N}$ | $R_{w,\text{cat}}=116.47\text{ N}$ ($\tau=1.254$, `-20.0%` vs $F_{x,p}$); $R_w+R_{f,\text{ITTC57}}=390.26\text{ N}$ (`+4.1%` vs $F_x$) | Archived record |
| **HB-3** | `lam_rankine` *(archived)* (`r4`, `M=960` cat BEM, $6\text{ m/s}$) | `w6_m2`: $F_{x,p}=145.51\text{ N}$, $F_x=374.79\text{ N}$, $F_{z,\text{dyn}}=-565.2\text{ N}$ | $R_{w,\text{cat}}=54.81\text{ N}$ ($\tau=0.615$); $R_w+R_f=328.61\text{ N}$ (`-12.3%`); $F_{z,\text{dyn}}=-890.5\text{ N}$ | Archived record |
| **HB-4** | `lam_wave_ib` *(archived)* (`wave_ib_forces_f64`, `138×33×26` SDF brick) | `w6_m2`: $F_{x,p}=145.51\text{ N}$, $F_x=374.79\text{ N}$, $F_{z,\text{dyn}}=-565.2\text{ N}$ | $R_p=78.59\text{ N}$ ($\tau_p=1.010$), $R_W=51.92\text{ N}$ ($\tau_W=1.042$); $R_p+R_f=352.38\text{ N}$ (`-6.0%`); $F_{z,\text{dyn}}=-625.4\text{ N}$ (`+10.7%`) | Archived record |
| **HB-6** | Coupled 2-DOF calm trim (`lam_rankine` + `lam_wave_ib` *(archived)* ↔ `lam_hydro`, 3 LCG/thrust cases) | `w6_free` (`+1.36°`), `w6_lcg2589` (`+0.17°`), `w6_fwd_T400` (`+0.19°`) | **`lam_rankine`**: `+1.07°` (`-0.29°`), `+0.10°` (`-0.07°`), `+0.13°` (`-0.06°`); **`lam_wave_ib`**: `+1.40°` (`+0.04°`), `-0.06°` (`-0.23°`), `-0.03°` (`-0.22°`) | Archived record |

---

## Journée (1992) Deep-Water Wigley Model IV Towing-Tank EFD (`scripts/validate_seakeeping_journee.py`)

Live Apple Silicon Metal GPU validation of `lam_seakeeping` (`sk0_sdf_two_level_craft`..`sk6`) against TU Delft Ship Hydromechanics Laboratory Report No. 0909 Table 8-IV (`validation/literature/journee_1992_wigley.json`, corrected 2003 reprint) for the true Model IV hull ($L = 3.00\text{ m}, B = 0.60\text{ m}, T = 0.1875\text{ m}, a_2 = 0.2, \nabla = 0.1560\text{ m}^3, m = 156.0\text{ kg}, KG = 0.1875\text{ m}, k_{yy} = 0.25 L$) at $F_n = 0.20$ ($U = 1.085\text{ m/s}$) in a deep Delft-scale 4-wall absorbing basin (`224×144×76 = 2,451,456` cells, $L_{\text{tank}} = 8.40\text{ m}, W = 5.40\text{ m}$ total / $4.20\text{ m}$ unsponged interior vs. TU Delft $4.22\text{ m}, h = 2.40\text{ m}, 0.375\text{ m}$ air headroom, $\Delta x = 3.75\text{ cm}$ [$T/\Delta x = 5.00$ exact], $\epsilon_{\text{sdf}} = 0.60\,\Delta x, \gamma = 1.0$, Group 2 wave amplitudes $2.26\text{–}2.61\text{ cm}$, window-matched calm drag tare; `--strict` enforced against `s1_journee_regression_bounds` in `validation/baselines.json`):

- **Hydrostatics & calm-water resistance:** Rest buoyancy **`1540.40 N`** vs. exact `1530.36 N` (**`+0.66%`**, **MET** `≤ 1%` target), heave stiffness $C_{33} = 12,193.3\text{ N/m}$ (**`-0.40%`**, **MET** `≤ 5%`), pitch stiffness $C_{55} = 5,596.4\text{ N}\cdot\text{m/rad}$ (**`-0.84%`**, **MET** `≤ 5%`); calm-water `R_calm = 6.534 ± 0.503 N` vs. Journée EFD `5.30 N` (`1.23×`, squat `-4.04 mm`, trim `-0.026°`).
- **Head-wave motions & added resistance (`10/11` `S1_seakeeping` targets met in `scripts/check_validation_targets.py`, `0` clamp hits, `--strict` PASS):**

| $\lambda / L$ | $A_0$ / $A_{\text{up}}$ (cm) | Heave RAO (VOF / EFD) | Pitch RAO (VOF / EFD) | Added Res. $\sigma_{AW}$ (VOF / EFD) | `S1` Gate (`≤10%` RAO / `≤20%` $\sigma_{AW}$) |
|---:|---:|---|---|---|---|
| `1.00` | `2.36` / `2.34` | **`0.582`** / `0.610` (`-4.6%`) | **`0.742`** / `0.690` (`+7.5%`) | **`6.22`** / `6.40` (`-2.8%`) | **ALL 3 MET** |
| `1.25` | `2.26` / `2.23` | **`0.888`** / `0.890` (`-0.2%`) | **`1.346`** / `1.400` (`-3.9%`) | **`5.89`** / `6.00` (`-1.8%`) | **ALL 3 MET** |
| `1.50` | `2.61` / `2.59` | **`0.949`** / `0.930` (`+2.1%`) | **`1.335`** / `1.455` (`-8.3%`) | **`2.01`** / `2.20` (`-8.6%`) | **ALL 3 MET** |
| `2.00` | `2.59` / `2.56` | **`0.980`** / `0.960` (`+2.1%`) | `1.195` / `1.340` (`-10.8%`) | `0.31` / `0.60` (ungated `< 1.0`) | Heave **MET**, Pitch `-10.8%` (`-3.6%` vs Tables 2+3+6 linear EFD `1.240`) |

---

## Potential-Flow Radiation, Viscous Roll Damping & `@grad` Hull Co-Design (`scripts/validate_roll_damping_and_hulme.py`, `lam_hydro/hull_roll_opt.lay`)

Live Apple Silicon Metal GPU & `@grad` validation benchmarks recorded in `validation/baselines.json` (`hullwave_radiation_and_roll_damping_gpu`):

- **Hulme (1982) Floating Hemisphere Radiation (`validation/literature/hulme_1982_hemisphere.json`):** `lam_hullwave` forced-oscillation sweep (C² quintic smoothstep ramp + exact 40-sample `lstsq` harmonic fit) matches exact 4-decimal analytical added mass and wave radiation damping (`k0*R = inf`: heave `A33/M = 0.5011` vs `0.5000` [`+0.22%`], surge `A11/M = 0.2805` vs `0.2732` [`+2.69%`]; finite frequency `k0*R = 0.5, 1.0, 2.0`: heave `A33` within `-0.6%..+4.1%`, `B33` within `+1.0%..+4.6%`, surge `A11` within `-6.4%..+5.7%`, `B11` within `-7.4%..-1.9%`).
- **DTMB 5512 6-DOF Roll Decay (`validation/literature/dtmb5415_roll_decay_pmm.json`, `Lpp = 3.048 m, φ0 = 10°`, 81 CAD-extracted sections):** Coupling `stdlib/roll_damping.lam` (Kato friction + Ikeda sectional eddy + forward-speed hull lift `B_L` + bilge-keel `B_BKN0/B_BKH0/B_BKL`, `B_W` excluded via `RollForceLedger`) raises zero-speed bare-hull decay from `0.0188` (wave only) to `0.0682` with zero period shift (`T_phi = 1.663 s`), and tracks IIHR advancing EFD at `Fr = 0.069` (`BH: 0.0700` vs `0.0622`; `BK: 0.1131` vs `0.1051`; `BK − BH: 0.0431` vs `0.0429`, `+0.5%`) and `Fr = 0.138` (`BH: 0.0860` vs `0.1241`; `BK: 0.1301` vs `0.1550`).
- **DSYHS Added Resistance in Head Seas (`validation/literature/dsyhs_raw_added_resistance.json`, `Fn = 0.25, λ/Lwl = 1.5, A = 14 mm`):** 100% WLS across both yachts; preserves the `Sysser16 > Sysser01` hull-form ranking (`Sysser01 Raw_nd = 0.2444` vs TU Delft `0.1935`; `Sysser16 Raw_nd = 0.5246` vs `0.2815`).
- **ACE Southern Ocean Equal-Energy JONSWAP 6-DOF Resonant Roll (`validation/literature/ace_full_scale_sea_state.json`, `q = 0.50 @ 1:46.6`, `Hs = 41.8 mm, Tp = 1.471 s`, `24` equal-energy components, `β = 65°, Fr = 0.069`):** Monotonic resonant roll suppression with invariant heave (`5.4 mm`) and pitch (`0.42°`) — `pot_only`: `4.21°` RMS (`8.94°` max) → `BH + Kato/Ikeda`: `3.84°` (`8.03°` max) → `BK + Kato/Ikeda`: `3.58°` (`-15.0%` RMS, `7.40°` max).
- **End-to-End `@grad` Variational B-Spline Hull + Bilge-Keel Co-Design (`lam_hydro/hull_roll_opt.lay`, `scripts/gen_hull_roll_opt.py`):** Verified across VM, C99, Rust, and exhaustive 1,331-coord central-FD `@grad` tests (`med_rel = 2.26e-10`, `max_rel = 8.38e-08`); live compiled C99 `@grad` VJP optimization (`VJP vs FD max_rel = 3.35e-10`) raises live hydrostatic roll damping ratio 3.8× (`ζ: 0.0224 → 0.0844` vs target `0.085`, `BM_T: 0.2775 → 0.1938 m`) while preserving displacement (`+0.20%`).

---

## Archived Solvers

Six archived solvers live under `archive/`: **`lam_rankine`**, **`lam_wave_ib`**, **`lam_urans`**, **`lam_kochin`**, **`lam_ad`**, and **`lam_froude`** (plus `archive/stdlib/panels.{lam,lay}`; see [`AGENTS.md`](../AGENTS.md)). Their runners still work as historical opt-in records, but they are not part of the active scorecard, and the historical tables below are not re-measured.

```bash
# Archived Phase 1 Froude panel, thin-ship Kochin & Kochin AD suites (`A1–A4`, `K1–K4`, `AD1`)
python3 scripts/run_validation.py --include-archived
python3 scripts/run_validation.py --only analytic,kochin,ad

# Phase 2 (M2) free-surface Rankine BEM and coupled sinkage-trim equilibrium (`future_phase_gates.M2_rankine_fs`, `m2_regression_bounds`)
# Exit codes: 2 on regression vs recorded baseline bounds, 1 on roadmap-gate gap only, 0 on all pass
python3 scripts/validate_rankine_m2.py
python3 scripts/validate_rankine_m2.py --mode regression
python3 scripts/validate_rankine_m2.py --backend metal --only kelvin,wigley

# 3D cut-cell SDF brick wave solver (`future_phase_gates.W1_wave_ib`)
python3 scripts/validate_wave_ib.py
python3 scripts/validate_wave_ib.py --only michell,kajitani,cat --skip-missing-bricks

# Archived Hummingbird suites (`HB-2`, `HB-3`, `HB-4`, `HB-6`)
python3 scripts/validate_hummingbird.py --include-archived
```

### Archived Phase 1 Froude Panel, Thin-Ship Kochin & Reverse-AD Record (`lam_froude`, `lam_kochin`, `lam_ad`)

| ID | Benchmark | Reference Type | Archived Kernels | Historical Result (C99) | Metal vs C99 Parity |
|---|---|---|---|---|---|
| **A1** | Single-panel exact Kochin Fourier–Laplace integral | Independent exact | `k1_quad_gauss9`, `k3_kochin_spectrum` | `3.25e-8` (gate `< 1e-7`, 3×3 GL order) | `1.22e-13` (`df64`) |
| **A2** | Single-panel exact Hess–Smith / Katz–Plotkin square $B, C$ | Independent exact | `f7_quad_1img` (`archive/lam_froude`) | Near-field `7.45e-14` (`< 1e-11`); far-field `1.11e-3` (`< 2e-3`, $O(a^2/h^2)$ blend) | `5.74e-7` (`f32`) |
| **A3** | Method-of-Images analytic BCs (rigid lid, $\phi=0$ free surface, $y$-symmetry) | Independent exact | `f2_katz_plotkin_4img` (`archive/lam_froude`) | On-axis lid `1.91e-16`, FS `1.46e-15`; off-axis $\phi_{\text{fs}}(0)=3.47\text{e-}18$, $\partial_z\phi_{\text{lid}}(0)=1.73\text{e-}14$, $y$-sym `0.00` | `f32` (`< 5e-6`) |
| **A4** | Extreme G2 geometries (near-waterline, `AR=50` foil, transom corner) | Numerical robustness | `f7_quad_1img` (`archive/lam_froude`) | `fault = 0x0`, finite outputs | `1.08e-7`–`2.41e-6` (`f32`) |
| **K1** | Thin Wigley ($B/L=0.02$) vs exact Michell (1898) integral (6 $F_n$) | Independent exact | `k1_quad_gauss9`, `k4_wave_resistance` | **`0.380%`** max (`-0.380%` to `+0.040%`, gate `<= 0.60%`) | `3.49e-14` (`df64`) |
| **K2** | Standard Wigley ($L=2.5\text{ m}$) vs Kajitani et al. (1983) / ITTC | Port-regression vs Chine + EFD trend | `k1_quad_gauss9`, `k4_wave_resistance` | `1.062%` max vs Chine baseline (`<= 2.0%`); thin-ship EFD ratio `0.91–1.48×` | `3.79e-14` (`df64`) |
| **K3** | Wigley Catamaran interference $\tau$ (Insel & Molland 1992 geometry, 15 cases) | Port-regression vs Chine | `k1_quad_gauss9`, `k4_wave_resistance` | `0.043%` max vs Chine baseline (`<= 0.50%`, all 15 match to 3 decimals) | `1.12e-14` (`df64`) |
| **K4** | Digitized Southampton NPL 4b Catamaran sweep (Report 71, 5 cases) | Port-regression vs Chine + EFD (Report 71) | `k1_quad_gauss9`, `k4_wave_resistance` | `1.865%` max vs Chine (`<= 2.0%`); **`10.31%`** max vs EFD (`<= 15.0%`) | `7.24e-15` (`df64`) |
| **AD1** | Thin Wigley end-to-end mesh wave-drag & 8,064-coord reverse AD | Self-consistency + central FD | `kochinMeshRw`, `ad0`/`ad1`/`ad2` | `0.00` primal parity vs `k4`; `5.07e-7` central-FD max rel (`< 1e-5`) | `9.04e-15` / `6.04e-11` (`df64`) |

### Phase 2 (M2) Verification Scorecard (`scripts/validate_rankine_m2.py`)

`scripts/validate_rankine_m2.py` reads and enforces both the roadmap gates in `validation/baselines.json` (`future_phase_gates.M2_rankine_fs`) and tighter per-point regression bounds (`m2_regression_bounds`), distinguishing new regressions (exit `2`) from known gaps to the roadmap gates (exit `1`, or exit `0` under `--mode regression`). Measured on 64-bit C99 against current sources (overall status: **FAIL — 16 roadmap gate gaps, 0 regressions**):

| ID | Benchmark | Recorded Gate (`baselines.json`) | Measured Result (64-bit C99) | Gate Status |
|---|---|---|---|---|
| **M2-1** | Lord Kelvin (1887) 3D ship-wave dispersion & bow/midship signature ($L=4\text{ m}$, `M=1,088`) | $\lambda$ rel err `<= 3.0%` | $F_n=0.289$: `2.40%` (`PASS`); $F_n=0.354$: `3.40%` (`GAP`); bow crest `+28.5/+37.4 mm`, midship trough `-14.0/-26.2 mm` | **FAIL** (1/2) |
| **M2-2** | Kajitani et al. (1983) / 17th ITTC Wigley wave resistance ($L=2.5\text{ m}$, 6 $F_n$, `M=784`) | $C_w$ vs EFD `<= 15.0%` / pt | $C_w \times 10^3 = 0.693 \to 2.234$ (`0.673–0.855×` EFD; rel err `14.51%`–`32.72%`; only $F_n=0.354$ within 15%), squat `-13.3..-43.3 N` | **FAIL** (5/6) |
| **M2-3** | Lamb (1932) / Duncan (1983) submerged NACA0012 trailing wave train ($h/c=1.034$) | $\lambda \le 3.0\%$, amplitude $\le 10.0\%$ (2D Lamb ref) | $\lambda=0.4094$ vs $0.4101\text{ m}$ (`0.15%`, `PASS`); 3D centerline $A=2.207\text{ mm}$ vs 2D infinite-span Lamb $3.143\text{ mm}$ (`29.79%`, `GAP` — includes known 3D lateral-spreading offset vs 2D reference) | **FAIL** (amp) |
| **M2-4** | Southampton NPL 4b Catamaran multi-block interference $\tau(S/L)$ at $F_n=0.50$ (Report 71) | $\tau$ vs EFD `<= 10.0%` / pt | `s0.2`: `1.359` vs `1.563` (`13.04%`, `GAP`); `s0.3`: `1.396` vs `1.423` (`1.91%`, `PASS`); `s0.4`: `1.163` vs `1.285` (`9.49%`, `PASS`); `s0.5`: `1.001` vs `1.221` (`18.05%`, `GAP`) | **FAIL** (2/4) |
| **M2-5** | R/V Athena Model 5365 (Jenkins 1984) hydrostatics & Rankine resistance/trim | $C_T$ vs EFD `<= 2.0%` / pt | Hydrostatics `PASS` ($C_{b,\text{mid}}=0.4632$ vs $0.4775$, `2.99%`; `m2` equilibrium state `(zwl=9.6e-14, theta=2.6e-14, GZ=-2.1e-18)`); $C_T$ err `34.95%` ($F_n=0.28$), `15.81%` ($0.48$), `14.70%` ($0.65$); trim `-0.061° -> +1.139°` vs EFD `+0.069° -> +2.017°` | **FAIL** (3/3 $C_T$) |
| **M2-6** | Series 64 Model 5s (Wellicome et al. 1999, Report 106) coupled sinkage–trim equilibrium | Trim vs EFD `<= 0.05°` / pt | Coupled `m2` sinkage: `+3.61%`, `-1.14%`, `-9.31%`, `-8.35% T` vs EFD `+1.80%`, `+6.76%`, `+6.86%`, `+6.03% T` (wrong sign at 3/4 speeds; no recorded sinkage gate, regression-bounded); `m2` trim `-0.068°`, `+0.300°`, `+0.681°`, `+0.583°` vs EFD `+0.499°`, `+1.254°`, `+1.468°`, `+1.684°` (`|dTrim| = 0.567°–1.101°`); `r5` at $F_n=0.30$: sink `+1.84% T`, trim `-0.054°` | **FAIL** (4/4 trim) |
