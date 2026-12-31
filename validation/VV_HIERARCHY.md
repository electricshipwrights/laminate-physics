# Application-Driven Validation Hierarchies & PIRT Tables

This document formalizes the **4-tier Validation Hierarchy (Pyramids)** and **Phenomena Identification and Ranking Tables (PIRT)** for `laminate-physics`, grounded in **Oberkampf & Trucano (2002)** (*Verification and Validation in Computational Fluid Dynamics*, SAND2002-0529 / *Prog. Aerosp. Sci.* 38(3):209–272, §2.4, §4.2, Figs. 4 & 8–9, pp. 65–67, 90–91).

---

## 1. Why Application-Driven Hierarchies (Not Just Solver Rungs)

The [web validation hub](../docs/validation.html) organizes benchmarks into **six capability rungs** (*1. Floating → 2. Waves → 3. Eddies → 4. Splashes → 5. Seakeeping → 6. Propulsion*). That 6-rung view is **solver-driven**: it answers *"what physics has each solver kernel been exercised on?"*

Oberkampf & Trucano (§4.2) show that **predictive confidence** for real engineering systems requires a complementary **application-driven 4-tier Validation Hierarchy** paired with a **PIRT**:

```text
                    /\
                   /  \     Tier 4: Complete System
                  / 4  \    Full-scale or operational craft under realistic sea states
                 /------\
                /        \  Tier 3: Subsystem Cases
               /    3     \ Operational component/subsystem (>= 3 coupled physics)
              /------------\
             /              \ Tier 2: Benchmark Cases
            /       2        \ 2-3 coupled physics on specially fabricated non-operational hardware
           /------------------\
          /                    \ Tier 1: Unit Problems
         /          1           \ Single element of physics, simple geometry, tight E1 uncertainty
        /------------------------\
```

Key principles enforced across `crates/lam-scorecard/src/suites.rs` and [`SCORECARD.md`](SCORECARD.md):

1. **Empirical validation vs. verification:** Exact analytical solutions, spectral DNS, MMS, and cross-code comparisons (OpenFOAM v2512, Capytaine, strip theory) verify equations ($E_3, E_4$) and are tracked under **Code / Solution Verification**. The 4-tier Validation Pyramid classifies **empirical physical experiments** ($E_1, E_2$) — though Unit-level verification problems (TGV, LeVeque swirl, Stokes waves, Hulme hemisphere) are noted at the base as numerical foundations.
2. **Tier depends on the application (§4.2.2, p. 67):** The same physical experiment can occupy different tiers in different application pyramids. For example, **SVA Potsdam PPTC VP1304** is a *Benchmark* open-water propeller test for a self-propelled ship (Tier 2), whereas **NACA 0012 2D section polars** are a *Unit Problem* (Tier 1) for both foiling multihulls and propeller blades, and **AMC tapered NACA 0009 3D foil** is a *Benchmark* (Tier 2) for hydrofoil appendages.
3. **Current Scorecard Distribution (`SCORECARD.md`):**
   - **1. Unit problems:** 2 empirical suites (`u1_foil` 2D sections `0/36`, `interfoam_dambreak` status-only), plus Ladson 2D lift slope (`1/1`) in `lit_pass2` → `1 / 37` Lab/EFD targets met (exposing the thin-TE 2D Cartesian foil drag gap directly at Tier 1).
   - **2. Benchmark cases:** 11 empirical suites (`lit_potential`, `hullwave_surface`, `hullwave_cad_seakeeping`, `roll_hulme`, `strip`, `interfoam_les`, `kw_sst`, `lit_viscous`, `lit_pass2`, `stretched_grid`, `journee`), `196 / 331` Lab/EFD targets met.
   - **3. Subsystem cases:** 3 empirical suites (`self_propulsion`, `hullwave_foiling_efd` HV1–HV8, `hullwave_seakeeping`, plus ONRT 5613 in `lit_pass2`), `2 / 4` scored Lab/EFD targets met (several subsystem delta-drag/trim metrics in `hullwave_foiling_efd` are currently `info` without qualification targets).
   - **4. Complete system:** **0 suites, `0 / 0` targets** — explicitly surfaced as our top structural validation gap (full-scale operational craft sea trials).

---

## 2. Three Application-Driven 4-Tier Validation Pyramids

### Application 1: High-Speed Foiling / Semi-Foiling Multihull (`foiling_multihull`)

*Intended operating regime:* Slender twin-hull / catamaran / SWATH craft with submerged or surface-piercing lifting hydrofoils and struts operating from displacement hump ($F_n \approx 0.45$) through high-speed foiling ($F_n \ge 0.8$, $U = 6\text{–}15\text{ m/s}$) in calm water and waves.

| Tier | Empirical Benchmarks & Datasets | Active Solvers & Suites | Coverage Status |
|---|---|---|---|
| **4. Complete System** | *Gap:* Full-scale foiling catamaran sea-trial telemetry (e.g., Hummingbird / F18 full-scale load-cell, IMU & ride-height trials in real sea states). *(Note: `hummingbird_openfoam.json` is cross-code CFD verification, not EFD; `ace_full_scale_sea_state.json` provides full-scale sea-state forcing only.)* | None (`0 / 0` EFD) | **Missing** |
| **3. Subsystem Cases** | **Catamaran + Stern Hull Vane** (`catamaran_hull_vane_2026.json`, HV1–HV8 foil+catamaran coupled drag & trim), **Bi-Stable Surface-Piercing Foil Ventilation** (`harwood_2016_ventilation.json` — archived, not yet scored in EFD runner), **6-DOF Foil-Stabilized Catamaran in Waves** (`hullwave_seakeeping` / HB-7–HB-8 cross-code) | `lam_hullwave` (`hullwave_foiling_efd`, `hullwave_seakeeping`), `lam_seakeeping` | **Partial** (HV3/HV7 EFD scored as `info`; Harwood 2016 ventilation not yet wired to scored EFD suite) |
| **2. Benchmark Cases** | **Southampton NPL Catamaran Series** (`southampton_npl_r71.json`, $s/L = 0.2\text{–}0.5$), **Glasgow SWATH 1 & 3** (`glasgow_swath_chun1988.json`), **AMC Tapered NACA 0009 3D Water-Tunnel Foil** (`zarruk_2014_amc_naca0009.json`), **Wadlin (1955) Submerged Foil + Strut** (`wadlin_1955_naca1232.json`), **NASA TP-3151 NACA 0015 3D Wing & Tip Vortex** (`mcalister_1991_naca0015_wing.json`), **Molland & Turnock NACA 0020 Low-AR Rudder** (`molland_turnock_naca0020_rudder.json`), **Bare Catamaran HV0** (`catamaran_hull_vane_2026.json`), **Wigley Catamaran** (Insel & Molland) | `lam_hullwave`, `lam_interfoam` (`lit_potential`, `hullwave_surface`, `u1_foil`, `lit_viscous`, `lit_pass2`) | **Strong** on NPL 4b, SWATH, AMC 0009, McAlister, Molland; **Partial** on Wadlin shallow-submergence breaking |
| **1. Unit Problems** | **2D NACA 0012 / 2412 Airfoil Polars** (`naca0012_ladson_tmr.json`, Abbott & von Doenhoff; `u1_foil`, `lit_pass2` VLM slope). *Verification base:* `cavitation` (NACA 0015 Schnerr–Sauer $-C_p = \sigma$), `les_tgv`, `vof_swirl`, `mms_consistency`, `solution_verification` | `lam_interfoam` (`u1_foil`), `lam_hullwave` (`lit_pass2`) | **Partial** (`u1_foil` 2D NACA 0012/2412 drag & coarse-grid lift miss targets; cavitation has no EFD sheet-length curve yet) |

---

### Application 2: Displacement / Planing Monohull in Calm Water & Seaways (`displacement_planing_monohull`)

*Intended operating regime:* Slender displacement ships, sailing yachts, transom-stern naval combatants, and prismatic/warped/stepped planing hulls in calm water, regular head/oblique waves, roll decay, and irregular storm seas.

| Tier | Empirical Benchmarks & Datasets | Active Solvers & Suites | Coverage Status |
|---|---|---|---|
| **4. Complete System** | *Gap:* Full-scale monohull sea trials (speed-power-trim-motion trials under measured directional wave spectra). `ace_full_scale_sea_state.json` provides satellite-validated Southern Ocean sea states (17,747 records) for forcing, but lacks paired full-scale ship response telemetry. | None (`0 / 0` EFD) | **Missing** |
| **3. Subsystem Cases** | **ONRT 5613 Free-Running 6-DOF Oblique-Wave Seakeeping** (`t2015_onrt_5613.json`, full-appendage hull + bilge keels + rudders + shafts), **Modern S-175 Extreme-Wave Green-Water / Slamming with Surge** (`s175_modern_extreme_waves.json` — archived, not yet wired to runner), **6-DOF Bilge-Keel + Wave-Radiation Coupled Roll in Irregular Seas** (`hullwave_seakeeping`, `roll_hulme`) | `lam_seakeeping` (`lit_pass2` ONRT), `lam_hullwave` (`hullwave_seakeeping`, `roll_hulme`) | **Partial** (ONRT head-wave RAOs currently miss target; oblique headings & S-175 modern slamming not yet scored) |
| **2. Benchmark Cases** | **Calm Resistance, Sinkage, Trim & Wet-to-Dry Transoms:** `wigley_kajitani_extended.json`, `series60_cb060.json`, `athena_5365.json`, `athena_5365_compendium_2007.json`, `series64_5s.json`, `series64_yeh1965.json`, `dsyhs_yachts.json`, `t2015_kcs_seakeeping.json` (C0), `t2015_jbc_wave_wake.json`, KVLCC2, DTC, `darpa_suboff.json`, `fridsma_planing_series.json` (Table 1), `dtmb_series62_4667.json`, `usna_n15_stepped_planing.json` (VPMM). **Regular Waves, Roll Decay, Static Drift & Slamming:** `journee_1992_wigley.json`, `t2015_kcs_seakeeping.json` (Case 2.10/2.11), `s175_container_ship.json`, `dsyhs_raw_added_resistance.json`, `fridsma_planing_series.json` (Table 2), `dtmb5415_roll_decay_pmm.json` (IIHR 5512 139-run BH/BK, Begovic, INSEAN $\beta=10^\circ$), MARIN SPHERIC Test 2 (`marin_spheric_test2_exp.json`) | `lam_hydro`, `lam_hullwave`, `lam_interfoam`, `lam_seakeeping`, `lam_seakeeping/seakeeping_strip` (`lit_potential`, `hullwave_surface`, `hullwave_cad_seakeeping`, `roll_hulme`, `strip`, `interfoam_les`, `kw_sst`, `lit_viscous`, `lit_pass2`, `stretched_grid`, `journee`) | **Strong** on hydrostatics, calm resistance, wet-to-dry transoms, Journée Wigley IV head waves, MARIN dam break; **Partial** on KCS/S-175 added resistance, DTMB static drift, Fridsma/Series 62 planing trim, USNA N15 VPMM |
| **1. Unit Problems** | **Martin & Moyce (1952) Dam-Break Water Column** (`interfoam_dambreak`), **3-Facility Wedge & Pyramid Water-Entry Slamming** (`wedge_slamming_drop_tests.json` — archived, not yet wired to scored runner). *Verification base:* `hulme_1982_hemisphere.json` (semi-analytic radiation), Stokes wave retention, `vof_swirl`, `les_tgv`, `mms_consistency`, `solution_verification` | `lam_interfoam` (`interfoam_dambreak`), `lam_hullwave` (`roll_hulme`) | **Partial** (wedge slamming drop tests archived but not yet wired to an automated runner) |

---

### Application 3: Self-Propelled Marine Vessel (`self_propelled_vessel`)

*Intended operating regime:* Displacement ship driven at self-propulsion equilibrium by a fixed-pitch (FPP) or controllable-pitch (CPP) marine propeller, capturing nominal hull wake, thrust deduction $1 - t$, wake fraction $1 - w$, open-water blade loading $(K_T, K_Q, \eta_0)$, oblique/behind-hull blade loads, and propeller cavitation.

| Tier | Empirical Benchmarks & Datasets | Active Solvers & Suites | Coverage Status |
|---|---|---|---|
| **4. Complete System** | *Gap:* Full-scale ship speed-power-RPM sea trials with measured shaft torque, thrust, and hull roughness allowance. | None (`0 / 0` EFD) | **Missing** |
| **3. Subsystem Cases** | **Tokyo 2015 JBC Case 1.5a Self-Propulsion** (`t2015_jbc_wave_wake.json`: coupled hull + MP687 actuator disk / FPP self-propulsion point $n, K_T, 1-t, 1-w$). *Gap:* Free-running self-propelled ship in waves (e.g., ONRT 5613 with active rotating propellers + rudder autopilot, KCS Case 2.11 self-propelled). | `lam_hullwave/self_propulsion.lay`, `lam_seakeeping` (`self_propulsion`) | **Partial** (JBC Case 1.5a meets 2/2 targets via actuator disk; behind-hull rotating-blade coupling and waves not yet validated against EFD) |
| **2. Benchmark Cases** | **SVA Potsdam PPTC VP1304 5-Bladed Skewed CPP** (`pptc_vp1304_propeller.json`: open-water $K_T, K_Q, \eta_0$, SMP'15 $\alpha=12^\circ$ oblique flow & cavitation breakdown), **DTNSRDC CPPs 4837 / 4739 / 4402** (`dtnsrdc_cpp_4837_4739_4402.json`: 4-quadrant off-design pitch & spindle moments), **Wageningen B-Series** (`wageningen_b_series.json`), **Bare-Hull Nominal Wake & Calm Resistance** (`t2015_jbc_wave_wake.json`, `t2015_kcs_seakeeping.json`, `darpa_suboff.json`, KVLCC2, DTC) | `lam_hullwave` (`prop_vlm_grad.lay`, `hullwave_vlm_grad`, `hullwave_vlm`, `prop_cad` [solver `geometry`]), `lam_interfoam` (`lit_potential`, `lit_viscous`, `stretched_grid`) | **Partial** (PPTC VP1304 VLM demo verified in Rung 6, but PPTC, DTNSRDC CPPs, Wageningen B-series, and JBC/KCS nominal wake plane contours are not yet scored in `SCORECARD.md`) |
| **1. Unit Problems** | **2D Airfoil Section Lift/Drag Polars** (`naca0012_ladson_tmr.json`, Abbott & von Doenhoff; `u1_foil`, `lit_pass2`), **Single-Blade 3D Wing & Tip Vortex** (`mcalister_1991_naca0015_wing.json`), **Sheet Cavitation Pressure Pinning** (`cavitation` verification). *Gap:* Isolated 2D hydrofoil cavitation bucket EFD ($C_L, C_D, L_c/c$ vs. $\sigma$). | `lam_interfoam` (`u1_foil`, `cavitation`), `lam_hullwave` (`lit_pass2`) | **Partial** (2D foil drag gap at Tier 1; no EFD cavitation bucket yet) |

---

## 3. Complete Mapping of All 36 Literature Datasets & 6 Rungs to Tiers

Every structured JSON file in [`validation/literature/`](literature/CATALOG.md) (36 datasets) is mapped below to its **Web Rung(s)**, **Reference Type**, **Validation Tier per Application Pyramid** (demonstrating Oberkampf & Trucano §4.2.2 tier dependence), and **Scorecard Suite(s)**:

| # | Dataset (`validation/literature/`) | Rung(s) | Ref Type | Tier (App 1: Foiling Multihull) | Tier (App 2: Monohull) | Tier (App 3: Self-Prop.) | Scorecard Suite(s) / Status |
|---:|---|---|---|---|---|---|---|
| 1 | `literature_validation.json` | 1, 2, 4 | EFD | Multi-tier master | Multi-tier master | Multi-tier master | `m1`, `lit_potential`, `lit_viscous`, `u1_foil` |
| 2 | `t2015_kcs_seakeeping.json` | 2, 4, 5 | EFD | — | **Benchmark** (calm, C2.10, C2.11) | **Benchmark** (hull wake C2.7) | `lit_viscous`, `hullwave_cad_seakeeping` |
| 3 | `t2015_jbc_wave_wake.json` | 2, 4, 6 | EFD | — | **Benchmark** (wave profile C1.3a) | **Subsystem** (C1.5a) / **Benchmark** (MP687) | `lit_potential`, `self_propulsion` |
| 4 | `t2015_onrt_5613.json` | 5 | EFD | — | **Subsystem** (6-DOF oblique) | **Subsystem** (free-running) | `lit_pass2` (head waves only so far) |
| 5 | `dtmb5415_roll_decay_pmm.json` | 1, 2, 4, 5 | EFD | — | **Benchmark** (roll decay, drift) | — | `lit_potential`, `lit_viscous`, `lit_pass2`, `kw_sst`, `hullwave_cad_seakeeping`, `roll_hulme` |
| 6 | `s175_container_ship.json` | 1, 5 | EFD | — | **Benchmark** (head-wave RAOs) | — | `lit_potential`, `lit_viscous`, `strip` |
| 7 | `s175_modern_extreme_waves.json` | 4, 5 | EFD | — | **Subsystem** (extreme slamming/surge) | — | *Archived; not yet wired to scorecard* |
| 8 | `series60_cb060.json` | 1, 2, 4 | EFD | — | **Benchmark** (calm $C_T$, trim) | **Benchmark** (hull baseline) | `lit_potential`, `lit_viscous` |
| 9 | `wigley_kajitani_extended.json` | 2, 4 | EFD | **Benchmark** (slender demihull) | **Benchmark** (wave profile, $C_w$) | — | `m1`, `lit_potential`, `hullwave_surface` |
| 10 | `journee_1992_wigley.json` | 5 | EFD | **Benchmark** (slender hull waves) | **Benchmark** (head-wave RAOs, $\sigma_{AW}$) | — | `journee`, `strip` |
| 11 | `hulme_1982_hemisphere.json` | 2, 5 | Semi-analytic | **Unit** *(verif. base)* | **Unit** *(verif. base)* | — | `roll_hulme` (code verification) |
| 12 | `ace_full_scale_sea_state.json` | 5 | Field obs. | **System** *(sea-state forcing)* | **System** *(sea-state forcing)* | **System** *(sea-state forcing)* | `roll_hulme` (wave forcing; no paired craft EFD) |
| 13 | `athena_5365.json` | 1, 2, 4 | EFD | **Benchmark** (transom stern) | **Benchmark** (calm $C_T$, trim) | — | `lit_potential`, `lit_viscous` |
| 14 | `athena_5365_compendium_2007.json` | 2, 4 | EFD | **Benchmark** (wet-to-dry transom) | **Benchmark** (duplicate-gage $C_T$, $C_w$) | — | `lit_potential`, `lit_viscous` |
| 15 | `series64_5s.json` | 1, 2 | EFD | **Benchmark** (slender monohull) | **Benchmark** (calm $C_T$, trim) | — | *Baked brick; not yet wired to scorecard* |
| 16 | `series64_yeh1965.json` | 2 | EFD | **Benchmark** (high-$F_n$ series) | **Benchmark** (27-model series) | — | *Archived; candidate blind hold-out (#240)* |
| 17 | `dsyhs_yachts.json` | 1, 2, 4 | EFD | — | **Benchmark** (heeled hydro, calm $C_T$) | — | `lit_potential`, `lit_viscous` |
| 18 | `dsyhs_raw_added_resistance.json` | 5 | EFD | — | **Benchmark** (added resistance in waves) | — | `roll_hulme` |
| 19 | `southampton_npl_r71.json` | 1, 2, 4 | EFD | **Benchmark** (catamaran $\tau$, transom) | **Benchmark** (monohull transom) | — | `m1`, `lit_potential`, `hullwave_surface`, `lit_viscous` |
| 20 | `hummingbird_openfoam.json` | 1, 2, 4, 5 | Cross-code | **Subsystem** *(cross-code verif., not EFD)* | — | — | `hummingbird`, `kw_sst` (code verification) |
| 21 | `glasgow_swath_chun1988.json` | 4 | EFD | **Benchmark** (twin-hull SWATH drag) | — | — | `lit_pass2` |
| 22 | `catamaran_hull_vane_2026.json` | 2, 4 | EFD | **Subsystem** (HV1–HV8) / **Benchmark** (HV0) | — | — | `hullwave_foiling_efd` |
| 23 | `fridsma_planing_series.json` | 1, 4, 5 | EFD | — | **Benchmark** (planing calm & head waves) | — | `lit_potential`, `lit_viscous` |
| 24 | `dtmb_series62_4667.json` | 4, 5 | EFD | — | **Benchmark** (warped planing $R/\Delta$) | — | `lit_pass2`, `stretched_grid` |
| 25 | `usna_n15_stepped_planing.json` | 4, 5 | EFD | — | **Benchmark** (stepped VPMM heave) | — | `lit_pass2` (`info` only; VPMM ref pending) |
| 26 | `wedge_slamming_drop_tests.json` | 4 | EFD | **Unit** (water-entry impact) | **Unit** (wedge/pyramid slamming) | — | *Archived; not yet wired to scorecard* |
| 27 | `darpa_suboff.json` | 4 | EFD | **Benchmark** (submerged body drag) | **Benchmark** (axisymmetric hull) | **Benchmark** (appendage wake base) | `lit_viscous`, `stretched_grid` |
| 28 | `wadlin_1955_naca1232.json` | 2, 4 | EFD | **Benchmark** (submerged foil + strut) | — | — | `hullwave_foiling_efd`, `lit_viscous`, `u1_foil` |
| 29 | `naca0012_ladson_tmr.json` | 2, 4 | EFD | **Unit** (2D airfoil $C_L, C_D, C_p$) | — | **Unit** (2D blade section) | `u1_foil`, `lit_pass2` |
| 30 | `mcalister_1991_naca0015_wing.json` | 2, 3, 4 | EFD | **Benchmark** (3D wing & tip vortex) | — | **Benchmark** (3D lifting surface) | `lit_pass2` (VLM; tip-vortex LES pending) |
| 31 | `zarruk_2014_amc_naca0009.json` | 4 | EFD | **Benchmark** (3D water-tunnel foil) | **Benchmark** (appendage foil) | **Benchmark** (3D hydrofoil blade) | `u1_foil` |
| 32 | `molland_turnock_naca0020_rudder.json` | 2, 4 | EFD | **Benchmark** (low-AR strut/rudder) | **Benchmark** (spade rudder) | **Benchmark** (rudder behind prop) | `lit_pass2` |
| 33 | `harwood_2016_ventilation.json` | 4 | EFD | **Subsystem** (surface-piercing ventilation) | — | — | *Archived; not yet wired to scored EFD suite* |
| 34 | `pptc_vp1304_propeller.json` | 6 | EFD | — | — | **Benchmark** (open-water, oblique, cav.) | Rung 6 demo; *not yet scored in `SCORECARD.md`* |
| 35 | `dtnsrdc_cpp_4837_4739_4402.json` | 6 | EFD | — | — | **Benchmark** (4-quadrant CPP, spindle) | *Archived; candidate blind hold-out (#240)* |
| 36 | `wageningen_b_series.json` | 6 | EFD | — | — | **Benchmark** (continuous $P/D$ series) | *Archived; not yet scored in `SCORECARD.md`* |

**Rung-to-Tier Crosswalk (`docs/validation.html` → `VV_HIERARCHY.md`):**
- **Rung 1 (Floating):** Hydrostatics & GZ — predominantly **Code Verification** (exact Wigley/Scribanti) + **Tier 2 Benchmark** EFD form checks (NPL, DSYHS, Series 60, Fridsma).
- **Rung 2 (Waves):** Potential-flow wave drag & VLM — **Tier 1 Unit** (2D Ladson slope), **Tier 2 Benchmark** (Wigley, Series 60, Athena, NPL 4b mono/cat, DTMB 5415, McAlister, Molland), **Tier 3 Subsystem** (Catamaran + Hull Vane).
- **Rung 3 (Eddies):** Single-phase LBM turbulence — **Code / Solution Verification** (TGV DNS, tandem wake, LBM SDF unit checks).
- **Rung 4 (Splashes):** Two-phase viscous VOF — **Tier 1 Unit** (2D NACA 0012/2412, Martin & Moyce dam break, wedge slamming), **Tier 2 Benchmark** (SUBOFF, MARIN dam break, 6-hull calm drag, wet-to-dry transoms, SWATH, AMC NACA 0009, Wadlin), **Tier 3 Subsystem** (surface-piercing ventilation — gap).
- **Rung 5 (Seakeeping):** Free vessels in waves — **Tier 2 Benchmark** (Journée Wigley IV, KCS C2.10, S-175, Fridsma waves, Series 62, DTMB 5415/5512 roll decay & static drift, DSYHS RAW), **Tier 3 Subsystem** (ONRT 5613, coupled foil-stabilized/bilge-keel 6-DOF irregular seas), **Tier 4 System** (ACE sea-state forcing only — craft telemetry gap).
- **Rung 6 (Propulsion):** Propellers & self-propulsion — **Tier 2 Benchmark** (PPTC VP1304, DTNSRDC CPPs, Wageningen B-series), **Tier 3 Subsystem** (JBC Case 1.5a self-propulsion).

---

## 4. Phenomena Identification and Ranking Tables (PIRT)

Following Oberkampf & Trucano (§4.2.2, §5 pp. 90–91), each phenomenon is ranked by:
- **Predictive Importance:** `High` (first-order impact on engineering design decision), `Medium` (secondary/regime-dependent), `Low` (minor/negligible in operating envelope).
- **Validation Coverage:** `Strong` (multiple scored EFD datasets meeting targets across regimes), `Partial` (some EFD coverage, misses targets, coarse resolution, or unscored), `Missing` (no scored empirical validation yet).

### PIRT 1 — High-Speed Foiling / Semi-Foiling Multihull

| Phenomenon | Importance | Coverage | Current Evidence & Primary Gap |
|---|---:|---:|---|
| Slender demihull wave resistance & twin-hull interference $\tau(s/L, F_n)$ | **High** | **Strong** | NPL 4b mono (9/9) & cat $s/L=0.2\text{–}0.5$ (20/20 met), SWATH 1 & 3 (16/16 met), Wigley cat |
| Wet-to-dry transom ventilation & dynamic sinkage/trim | **High** | **Strong** | Athena 5365 (10/10 hullwave, 6/6 SST), NPL 4b (4/4 SST), DTMB 5415; validated across wet/transitional/dry regimes |
| 3D submerged hydrofoil lift, pitching moment & induced drag ($L/D$) | **High** | **Partial** | AMC NACA 0009 `4/9` met on `s90` in current `u1_foil` scorecard ($C_L$ 2/3, $C_M$ 2/3, $C_D$ 0/3; finer `s128` study achieves `8/9` in `HYDROFOIL_VALIDATION_REPORT.md`), McAlister AR=6.6 & Molland AR=3 VLM strong; **Gap:** thin-TE 2D section drag (`u1_foil` 0/36 Unit targets) & Cartesian GCIBM sub-cell $z$-shift sensitivity (HB-9) |
| Shallow-submergence foil–free-surface wave interaction & wave breaking ($h/c \le 1$) | **High** | **Partial** | Wadlin 1955 lift ratio vs biplane theory met; **Gap:** direct EFD $C_L, C_D$ at shallow submergence ($h/c = 0.5\text{–}1.0$) with free-surface wave breaking & spray |
| Sheet / tip-vortex cavitation inception & lift breakdown | **High** | **Missing** | Schnerr–Sauer pressure pinning ($-C_p = \sigma$) verified (`cavitation`), but **no EFD cavitation bucket / lift-loss curve** wired yet |
| Surface-piercing strut/foil ventilation inception & hysteresis | **High** | **Missing** | `harwood_2016_ventilation.json` archived, but **not yet executed/scored** in a two-phase validation runner |
| Coupled hull + foil 6-DOF ride-height & wave-response dynamics | **High** | **Partial** | Catamaran Hull Vane EFD (`hullwave_foiling_efd`) tracks 5/5 regimes (HV3/HV7 currently unscored `info`); Hummingbird HB-7/HB-8 is cross-code OpenFOAM only |
| Foil-tip vortex wake interaction on aft/tandem foils | **Medium** | **Partial** | `les_tandem` verification exists; McAlister TP-3151 tip-vortex core velocity EFD not yet compared against `lam_les` / `lam_interfoam` |
| Full-scale sea-state craft loads & seakeeping | **High** | **Missing** | Tier 4 gap (`0 / 0` EFD) |

### PIRT 2 — Displacement / Planing Monohull in Calm Water & Seaways

| Phenomenon | Importance | Coverage | Current Evidence & Primary Gap |
|---|---:|---:|---|
| Hydrostatics, heeled stability ($GZ$) & metacentric stiffness ($C_{33}, C_{44}, C_{55}$) | **High** | **Strong** | Exact Scribanti/Wigley verification + NPL, DSYHS, Series 60, Fridsma, Journée stiffnesses within 1% |
| Calm-water viscous + wave resistance ($C_T$) & form factor ($1+k$) | **High** | **Strong** | SUBOFF (`9/9` met on `stretched_grid`; `0/9` on uniform-grid `lit_viscous`), Athena, NPL 4b, KCS, DSYHS 01, Series 60, DTMB 5415, Fridsma A |
| Regular head-wave heave & pitch RAOs (moderate steepness) | **High** | **Strong** | Journée Wigley IV (10/11 targets met at 3.75 cm), KCS Case 2.10 heave (1–7%), S-175 strip & VOF, Fridsma (7/9) |
| Added resistance in waves ($\sigma_{AW}, \Delta C_T$) at moderate-to-high steepness | **High** | **Partial** | Journée Wigley IV 3/3 $\sigma_{AW}$ met; **Gap:** KCS Case 2.10 $\Delta C_T$ and DSYHS RAW still show systematic bias on coarser grids / high wave steepness |
| Viscous roll damping (eddy, friction, lift, bilge keels) & roll decay | **High** | **Partial** | DTMB 5512 $T_\phi$ within 0.8%, $Fr=0.069$ `BK−BH` within +0.5% (`roll_hulme`); **Gap:** higher-speed $Fr=0.138$ roll damping under-predicted (`0.086` vs `0.124` BH) and full-VOF bilge-keel vortex shedding not yet benchmarked across all 139 IIHR runs |
| Oblique-wave 6-DOF motions, static drift & maneuvering forces ($F_Y, M_Z$) | **High** | **Partial** | Stretched SST+PLIC improved DTMB 5415 $\beta=10^\circ$ static drift (`4/9` met on `simman.*` in `lit_pass2`, plus `1/1` roll period); **Gap:** ONRT 5613 head-wave RAOs miss (`0/2`) and oblique headings ($-45^\circ, -90^\circ, -135^\circ$) & PMM yaw derivatives not yet scored |
| Planing hull dynamic lift, spray-root wetting, trim & stepped ventilation | **High** | **Partial** | Fridsma A (7/9) & Series 62 deep-water $R/\Delta$ tested; **Gap:** planing trim accuracy, spray-rail separation, and USNA N15 stepped VPMM forced-heave EFD not yet scored |
| Green-water deck loading & water-entry slamming peak pressure | **Medium** | **Partial** | MARIN SPHERIC Test 2 H4/H2/P1 scored (`interfoam_les`); **Gap:** `wedge_slamming_drop_tests.json` & `s175_modern_extreme_waves.json` not yet wired to scored runners |
| Irregular directional sea wave-group preservation & extreme roll statistics | **Medium** | **Partial** | 60 s JONSWAP $H_s$ retention 99.6% with `k-ω SST` (code verification), ACE sea-state forcing archived; **Gap:** no EFD irregular-wave craft response dataset scored |

### PIRT 3 — Self-Propelled Marine Vessel

| Phenomenon | Importance | Coverage | Current Evidence & Primary Gap |
|---|---:|---:|---|
| Open-water propeller thrust, torque & efficiency ($K_T, K_Q, \eta_0$ vs. $J$) | **High** | **Partial** | PPTC VP1304 VLM matches $K_T$ within `-3.5%/+2.5%` in Rung 6 demo; **Gap:** not yet in `SCORECARD.md`, and viscous $K_Q$ / blade-section drag relies on empirical profile-drag correlation |
| Effective hull wake fraction ($1-w$) & thrust deduction ($1-t$) | **High** | **Partial** | JBC Case 1.5a meets `2/2` targets ($n, K_T$; $1-t = 0.820$ vs $0.803$ EFD) via actuator-disk coupling; **Gap:** single hull case only, no KCS/KVLCC2 cross-check |
| Nominal wake field spatial distribution ($u_x(r, \theta)$ at propeller plane) | **High** | **Partial** | KCS Case 2.7 outer stern wake (`r > 1.15 R_p`, 131 PIV points) & bare-hull disk $1-w_n$ are now scored in `local_fields` (`#243`, `L5_flow_field`); **Gap:** powered-propeller inner slipstream (actuator-disk/VLM coupling) & JBC stern wake contours remain un-scored |
| Off-design 4-quadrant CPP loading & blade spindle moment ($K_{MH}, K_{MC}$) | **Medium** | **Missing** | `dtnsrdc_cpp_4837_4739_4402.json` & `wageningen_b_series.json` archived, not yet scored (ideal blind hold-out for `#240`) |
| Oblique-flow / behind-hull cyclic blade loading & propeller cavitation | **High** | **Missing** | PPTC SMP'15 $\alpha=12^\circ$ oblique flow & $J=1.019$ cavitation breakdown are archived in `pptc_vp1304_propeller.json` but not yet wired to a viscous/cavitating validation runner |
| Full-scale speed-power-RPM self-propulsion sea trials | **High** | **Missing** | Tier 4 gap (`0 / 0` EFD) |

---

## 5. Highest-Leverage Validation Gaps (Priority Queue)

Synthesizing all three PIRTs (ranked by **High Importance × Missing/Partial Coverage**):

1. **Tier 1 Thin-TE 2D/3D Foil Drag & Separation (`u1_foil` 0/36; 1/37 across all Tier 1 Unit targets):** Cartesian GCIBM drag bias on thin trailing edges is the single largest Unit-level drag on predictive confidence for both foiling multihulls and propeller blade sections.
2. **Surface-Piercing Ventilation & Hydrofoil Cavitation EFD:** Wire `harwood_2016_ventilation.json` and PPTC SMP'15 / 2D hydrofoil cavitation bucket EFD into scored validation runners (currently `Missing` despite `High` importance).
3. **Propeller Open-Water & Powered Wake-Plane Validation (PIRT 3):** Kajitani/JBC hull wave profiles (`L3`), SUBOFF $C_p$/$C_f$ (`L3`/`L4`), NACA 0012 $C_p$ (`L3`), and KCS Case 2.7 outer stern wake (`L5`) are now scored via `#243`; remaining gap is promoting `pptc_vp1304_propeller.json` open-water curves and behind-propeller inner-disk wake validation into `SCORECARD.md`.
4. **Oblique-Wave 6-DOF Maneuvering & High-Steepness Added Resistance:** Close the ONRT 5613 head/oblique wave gap (`0/2`), score all 5 headings, and improve high-steepness added resistance ($\Delta C_T$ on KCS / DSYHS RAW) and planing trim (`dtmb_series62_4667`, `usna_n15_stepped_planing`).
5. **Blind Calibration vs. Validation Separation (`#240`):** Reserve archived un-wired series (`series64_yeh1965.json`, `dtnsrdc_cpp_4837_4739_4402.json`, held-out DSYHS hulls, held-out NPL spacings) as strict frozen-parameter blind validation sets.
6. **Tier 4 Complete-System Full-Scale Sea Trials:** Partner/ingest open full-scale craft trial telemetry (speed, trim, shaft power, 6-DOF IMU + directional wave buoy) to populate Tier 4 (`0 / 0`).
