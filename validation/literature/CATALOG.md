# Towing-Tank & Empirical Boat-Hull Validation Catalog

Comprehensive catalog of empirical hydrodynamic datasets, analytical hull equations, verified offset tables, and reproducible third-party CAD pipelines harvested for validating the Laminate CFD solvers (`lam_hydro`, `lam_kochin`, `lam_rankine`, `lam_wave_ib`, `lam_vof`, `lam_urans`, `lam_les`, `lam_interfoam`, `lam_seakeeping`).

All **19 JSON datasets** in [`validation/literature/`](./) (6 pre-existing on `main` + 13 newly extracted) contain only published factual data tables, academic citations, analytical hull equations, or open-licensed offset tables with pinned source URLs/DOIs and SHA-256 provenance hashes. Third-party CAD archives (IGES / STEP / STL) are **never committed to git**; they are downloaded on demand into `~/.cache/laminate-physics/cad/` (or `$LAMINATE_CAD_CACHE`) and baked into two-level SDF bricks by [`scripts/bake_cad_bricks.py`](../../scripts/bake_cad_bricks.py) or [`scripts/bake_reference_bricks.py`](../../scripts/bake_reference_bricks.py).

---

## 1. Complete Dataset Inventory (`validation/literature/*.json`)

### A. Benchmark Ship Hulls (ITTC / Tokyo 2015 / Gothenburg 2010 / SIMMAN)

| Dataset JSON | Hull / Series | Scale & Dimensions | Empirical Measurements Included | Geometry / CAD Baker | Solvers Validated |
|---|---|---|---|---|---|
| [`literature_validation.json`](literature_validation.json) | Master summary: Wigley, NPL Catamarans, DTMB 5415, KCS, JBC, DTC, DSYHS 1/16/19/20, Duncan 1983, Wadlin 1955, Abbott & von Doenhoff 1959, Hoerner 1965, Harwood 2016 | Multi-hull summary | Calm $C_T$, $C_w$, sinkage, trim, catamaran $\tau$, hydrofoil $C_L$/$C_D$, ventilation boundaries | See individual bakers below | All solvers |
| [`t2015_kcs_seakeeping.json`](t2015_kcs_seakeeping.json) | **KCS** (KRISO Container Ship) — Tokyo 2015 Cases 2.1, 2.7, 2.10, 2.11 | MOERI 1:31.6 ($L_{pp}=7.2786\text{ m}$), Force 1:52.67 ($4.367\text{ m}$), IIHR 1:75.24 ($3.057\text{ m}$) | Calm $C_T$/sinkage/trim vs $F_n$, Case 2.10 head-wave heave/pitch/added resistance (C0–C5), Case 2.11 oblique-wave 4-DOF motions (C1–C5), Case 2.7 nominal wake summary | `bake_cad_bricks.py --only kcs` (T2015 SVA IGES) | `lam_interfoam`, `lam_seakeeping`, `lam_wave_ib`, `lam_urans` |
| [`t2015_jbc_wave_wake.json`](t2015_jbc_wave_wake.json) | **JBC** (Japan Bulk Carrier) — Tokyo 2015 Cases 1.1a–1.9 | NMRI 1:40 ($L_{pp}=7.00\text{ m}, T=0.4125\text{ m}, C_B=0.858$) | Case 1.3a 20-station experimental hull wave profile ($\zeta/L_{pp}$ vs $x/L_{pp}$), MP687 propeller open-water curves ($K_T, K_Q, \eta_0$ vs $J$) | `bake_cad_bricks.py --only jbc` (T2015 NMRI IGES) | `lam_interfoam`, `lam_wave_ib`, `lam_urans`, `lam_les` |
| [`t2015_onrt_5613.json`](t2015_onrt_5613.json) | **ONR Tumblehome (ONRT)** Model 5613 — Tokyo 2015 Cases 3.12 & 3.13 | IIHR 1:48.935 ($L_{wl}=3.147\text{ m}, B=0.384\text{ m}, T=0.112\text{ m}, \Delta=72.6\text{ kg}$) | Free-running course-keeping & 6-DOF seakeeping steady stats + decimated EFD time histories across 5 wave headings ($0^\circ, -45^\circ, -90^\circ, -135^\circ, 180^\circ$) | Cached full-appendage IGES (`onrt_wo_gap.zip`, see §3) | `lam_seakeeping` (6-DOF oblique/quartering waves) |
| [`s175_container_ship.json`](s175_container_ship.json) | **ITTC S-175** Container Ship (15th/16th/17th ITTC Seakeeping Benchmark) | Full scale $L_{pp}=175.0\text{ m}, B=25.4\text{ m}, T=9.5\text{ m}, C_B=0.572$ (baked at 1:50 = $3.50\text{ m}$) | Full 24-station ShipX MGF offset table (`+0.04%` vol vs Capytaine), full inertia & hydrostatic stiffness matrices, ITTC benchmark test matrix ($F_n=0.275$) | `bake_reference_bricks.py --only s175` (embedded MGF offsets, Apache-2.0) | `lam_hydro`, `lam_seakeeping`, `lam_rankine` |
| [`series60_cb060.json`](series60_cb060.json) | **Series 60** (Todd 1963, DTMB Report 1712; SRI & Gerritsma/Beukelman via Zenodo 25274158) | IIHR 3.048 m geosim ($L/B=7.5, B/T=2.5, C_B=0.60$); all 5 parent $C_B \in \{0.60..0.80\}$ offsets | Full Todd DTMB 1712 offset tables (all 5 parent $C_B$), SRI $C_T$, $C_{WP}$, sinkage, trim vs $F_n$, plus $C_B=0.70$ forced-oscillation heave/pitch added mass & damping ($a_{33}, b_{33}, a_{55}, b_{55}$) | `bake_reference_bricks.py --only series60_cb060` (embedded Todd 1712 offsets) | `lam_hydro`, `lam_kochin`, `lam_rankine`, `lam_wave_ib`, `lam_seakeeping` |
| **KVLCC2** & **DTC** | KRISO VLCC2 Tanker (SIMMAN/G2010/T2015) & Duisburg Test Case (el Moctar et al. 2012) | KVLCC2 1:58 ($L_{pp}=5.517\text{ m}, C_B=0.810$); DTC 1:59.407 ($L_{pp}=5.976\text{ m}, C_B=0.661$) | Calm resistance & sinkage/trim in `literature_validation.json` (DTC); SIMMAN/G2010/T2015 particulars & verified displacements | `bake_cad_bricks.py --only kvlcc2,dtc` (SIMMAN IGES + OpenFOAM STL) | `lam_interfoam`, `lam_urans`, `lam_les`, `lam_wave_ib` |

### B. Mathematical & Slender Monohull Benchmarks (Wigley, Series 64, R/V Athena)

| Dataset JSON | Hull / Series | Scale & Dimensions | Empirical Measurements Included | Geometry / CAD Baker | Solvers Validated |
|---|---|---|---|---|---|
| [`wigley_kajitani_extended.json`](wigley_kajitani_extended.json) | **Wigley Parabolic Hull** — Kajitani et al. (1983, 17th ITTC) + Zenodo 25274158 | UT $L=2.5\text{ m}$, SRI $L=4.0\text{ m}$, IHI $L=6.0\text{ m}$ ($L/B=10, B/T=1.6$) | Kajitani Table 1 hull wave profiles (UT 2.5 m Free & Fixed, 26 stations × 6 $F_n$), pressure resistance $C_{PR}$, UT/SRI/IHI geosim $C_T$, $C_{WP}$, sinkage, trim, plus Wigley I $F_n=0.30$ forced-oscillation heave/pitch coefficients | `bake_reference_bricks.py --only wigley_kajitani,wigley_thin_michell` (exact analytical equation) | `lam_kochin`, `lam_rankine`, `lam_wave_ib`, `lam_interfoam`, `lam_seakeeping` |
| [`journee_1992_wigley.json`](journee_1992_wigley.json) | **Delft 4-Hull Wigley Seakeeping Series** — Journée (1992, TU Delft Rep. 0909) | Wigley I–IV ($L=3.0\text{ m}, B=0.30\text{ m}, T=0.1875\text{ m}$) | Forced heave/pitch added mass & damping, wave-exciting forces/moments, regular head-wave heave/pitch RAOs & phases at $F_n \in \{0.2, 0.3, 0.4\}$ | Analytical Wigley I–IV formulas | `lam_seakeeping`, `lam_rankine` |
| [`athena_5365.json`](athena_5365.json) & [`athena_5365_compendium_2007.json`](athena_5365_compendium_2007.json) | **R/V Athena Model 5365** — Jenkins (1984, DTNSRDC-84/024) & Ratcliffe et al. (2007, NSWCCD-50-TR-2007/063) | Scale 1:8.25 ($L_{pp}=5.69\text{ m}, B=0.835\text{ m}, T=0.184\text{ m}$, transom stern) | Complete offset table + Jenkins calm $C_T$/trim; Ratcliffe 2007 duplicate Kistler + Block Gage bare-hull drag, FP/AP sinkage & trim, longitudinal wave-cut $C_w$ across $F_n=0.14\text{–}0.83$ | `bake_reference_bricks.py --only athena_5365` (embedded offsets) | `lam_hydro`, `lam_rankine`, `lam_wave_ib`, `lam_interfoam` |
| [`series64_5s.json`](series64_5s.json) & [`series64_yeh1965.json`](series64_yeh1965.json) | **DTMB Series 64** — Yeh (1965, DTMB Report 1958) & Wellicome et al. (1999, Ship Sci. Rep. 106) | Model 5s ($L=1.6\text{ m}$) + all 27 Yeh (1965) parent models ($L=10\text{ ft} = 3.048\text{ m}, C_B \in \{0.35, 0.45, 0.55\}$) | Model 5s offsets + sinkage/trim/resistance; Yeh (1965) Tables I & II (all 27 models' particulars) + Table III raw towing-tank speed/resistance curves for Models 4787, 4788, 4796 | `bake_reference_bricks.py --only series64_5s` (embedded offsets) | `lam_hydro`, `lam_kochin`, `lam_rankine`, `lam_wave_ib` |

### C. Sailing Yachts, Catamarans & Small Craft

| Dataset JSON | Hull / Series | Scale & Dimensions | Empirical Measurements Included | Geometry / CAD Baker | Solvers Validated |
|---|---|---|---|---|---|
| [`dsyhs_yachts.json`](dsyhs_yachts.json) | **Delft Systematic Yacht Hull Series (DSYHS)** — Gerritsma et al. (1981), Keuning & Sonnenberg (1998), 4TU CC0 + UCI | 50+ bare yacht canoe bodies, model scale $L_{wl}=1.60\text{ m}$ & full scale $L_{wl}=10.0\text{ m}$ | Complete manifest of **61 CC0 IGES CAD files** (Sysser 01–50+, standard keel & rudder), complete model-scale & full-scale hydrostatics at **$0^\circ, 10^\circ, 20^\circ, 30^\circ$ heel**, and all **308 UCI upright towing-tank resistance runs** across 22 hulls ($F_n=0.125\text{–}0.450$) | `bake_cad_bricks.py --only dsyhs_sysser01,dsyhs_sysser16,dsyhs_sysser19,dsyhs_sysser20` (4TU CC0 IGES archive) | `lam_hydro` (heeled stability!), `lam_kochin`, `lam_rankine`, `lam_wave_ib`, `lam_interfoam` |
| [`southampton_npl_r71.json`](southampton_npl_r71.json) | **Southampton NPL Catamaran Series** — Molland, Wellicome & Couser (1994, Report 71) | 10 models (`3b`–`6c`, $L=1.60\text{ m}, L/B=7\text{–}15.1, B/T=1.5\text{–}2.5, S/L=0.2\text{–}0.5$) | Normalized NPL offset table, calm monohull & catamaran $C_T, C_w, (1+\beta k)$, wave interference $\tau(S/L, F_n)$, trim & sinkage | `bake_reference_bricks.py --only npl4b` (embedded offsets) | `lam_hydro`, `lam_kochin`, `lam_rankine`, `lam_wave_ib`, `lam_interfoam` |
| [`hummingbird_openfoam.json`](hummingbird_openfoam.json) | **Hummingbird (NACRA F18) Catamaran** — Electric Shipwrights (2026) OpenFOAM v2512 benchmark | Full scale $L=5.488\text{ m}, B_{\text{demi}}=0.370\text{ m}, T=0.241\text{ m}, S=2.211\text{ m}$ | 121×85 demihull offsets, calm fixed/free 2-DOF runs, meshed-foil calm & Ventus cross-checks, regular head-wave seakeeping ($H=0.36\text{ m}, T=2.4\text{ s}$), 14-case parametric matrix, isolated T-foil+strut RANS polars | `bake_reference_bricks.py --only hummingbird` (embedded offsets) | All solvers (`HB-1`..`HB-9`) |

### D. Planing Hulls (Prismatic & Stepped)

| Dataset JSON | Hull / Series | Scale & Dimensions | Empirical Measurements Included | Geometry / CAD Baker | Solvers Validated |
|---|---|---|---|---|---|
| [`fridsma_planing_series.json`](fridsma_planing_series.json) | **Fridsma Constant-Deadrise Planing Series** — Fridsma (1969, Stevens Rep. R-1275; 1971, R-1495) | 5 prismatic models: $B=0.2286\text{ m}$ (9 in), $L/B \in \{4, 5, 6\}$, $\beta \in \{10^\circ, 20^\circ, 30^\circ\}$ | Exact Fig. 1 analytical bow/keel/chine equations, verified Model A ($L/B=5, \beta=20^\circ$) offset table, complete **Table 1** (16 configurations A–P smooth-water trim/rise/drag across $V/\sqrt{L}=2, 4, 6$), complete **Table 2** (all 102 regular head-wave heave/pitch/added-resistance/CG & bow accelerations) | `bake_reference_bricks.py --only fridsma_a` (exact analytical equations) | `lam_interfoam`, `lam_seakeeping`, `lam_vof` (high-speed planing & slamming!) |
| [`usna_n15_stepped_planing.json`](usna_n15_stepped_planing.json) | **USNA N15 Double-Stepped Planing Hull** — Franciosa, Morabito, Beaver & Brizzolara (2026, Zenodo 23017862, CC-BY-4.0) | USNA 120 ft tank model ($L=1.560\text{ m}, B=0.337\text{ m}, \Delta=14.7\text{ kg}, F_{r\nabla}=4.0$) | 106,012-tri STL geometry metadata + parsed MAT v5 phase-averaged VPMM forced-heave hydrodynamic forces & moments (`inWater`, `inAir`, `noInertial` across heave amplitudes & frequencies) | Cached CC-BY-4.0 binary STL (`N15_model.stl`, see §3) | `lam_interfoam`, `lam_seakeeping` (stepped planing & ventilated cavities) |

### E. Submerged Bodies & Hydrofoils

| Dataset JSON | Hull / Foil | Scale & Dimensions | Empirical Measurements Included | Geometry / CAD Baker | Solvers Validated |
|---|---|---|---|---|---|
| [`darpa_suboff.json`](darpa_suboff.json) | **DARPA SUBOFF** Axisymmetric Submarine — Groves et al. (1989, DTRC/SHD-1298-01) & Liu & Huang (1998, CRDKNSWC/HD-1298-11) | DTMB Model 5470 ($L=4.356\text{ m}, D=0.508\text{ m}, V=0.6992\text{ m}^3, S=5.9858\text{ m}^2$) | Exact Table 1 Groves et al. piecewise analytical radius $r(x)$ + 201-pt verified axial profile (`-0.11%` vol / `-0.07%` wetted area), complete **Table 14** DTMB towing-tank total resistance for all 5 configurations (AFF-1 bare hull, AFF-3, AFF-6, AFF-7, AFF-8 full appendages) across 5.93–17.99 kt, plus Table 13 bare-hull $C_p$ & $C_f$ taps | Exact analytical axisymmetric equations in JSON | `lam_urans`, `lam_les`, `lam_interfoam` (3D turbulent BL & form drag without free-surface) |
| [`wadlin_1955_naca1232.json`](wadlin_1955_naca1232.json) | **NACA 64₁A412 Hydrofoil + 66₁-012 Strut** — Wadlin, Shuford & McGehee (1955, NACA Report 1232) | Langley Tank No. 1 & 2, aspect ratios 4, 6, 10, chord $c=0.1016\text{ m}$ (4 in), submergence $d/c=0.5\text{–}6.0$ | Exact Table I airfoil & strut coordinates + Langley towing-tank test matrix (paired with $C_L, C_D$ finite-submergence tables in `literature_validation.json`) | Exact Table I coordinates in JSON | `lam_interfoam`, `lam_les`, `lam_rankine` (free-surface hydrofoil lift loss & wave drag) |

---

## 2. Reproducible SDF Brick Bakers (`scripts/bake_reference_bricks.py` & `scripts/bake_cad_bricks.py`)

### Offset-Table & Analytical Reference Bricks (`scripts/bake_reference_bricks.py`)
No external downloads required; reproduces directly from `validation/literature/*.json`:
- Existing 7 hulls: `athena_5365`, `series64_5s`, `npl4b`, `wigley_kajitani`, `wigley_thin_michell`, `wigley_catamaran`, `hummingbird`
- **New 3 hulls (verified PASS across all SDF accuracy & volume gates):**
  - `series60_cb060` (`h = 8 mm`, `vol brick vs table -0.04%`, `table vs ref -1.07%`)
  - `s175` (1:50 model scale, `h = 8 mm`, `vol brick vs table +0.02%`, `table vs ref +0.02%`)
  - `fridsma_a` (Model A, `C_Δ = 0.608`, `h = 4 mm`, `vol brick vs table -0.12%`, `table vs ref +0.01%`)

### Third-Party CAD Bricks (`scripts/bake_cad_bricks.py`)
Downloads pinned-SHA-256 archives into `~/.cache/laminate-physics/cad/`, tessellates IGES with OpenCASCADE `DRAWEXE` (or reads `.stl.gz` directly), and bakes verified two-level SDF bricks:
- Existing 3 hulls: `kcs`, `jbc`, `dtmb5415`
- **New 6 hulls:** `kvlcc2`, `dtc`, `dsyhs_sysser01`, `dsyhs_sysser16`, `dsyhs_sysser19`, `dsyhs_sysser20` (see [`../bricks/README.md`](../bricks/README.md) for per-hull fidelity & volume check tables).

---

## 3. Locally Cached Complex / Non-Single-Valued CAD Archives (Not Baked via `y = h(x, z)`)

Two additional open CAD models have been downloaded and verified (staged in `~/.cache/laminate-physics/cad/`), but contain non-single-valued features (shafts/struts/bilge keels or overhanging transverse planing steps) that require direct 3D triangle-mesh SDF baking rather than single-valued `y = h(x, z)` half-breadth ray-casting:

| Hull | Local Cache Path | Source URL | SHA-256 | Geometry Details |
|---|---|---|---|---|
| **ONR Tumblehome (ONRT 5613)** full-appendage | `~/.cache/laminate-physics/cad/onrt/onrt_wo_gap.zip` | `https://t2015.nmri.go.jp/file/Geometry_IGES_files/onrt/onrt_wo_gap.zip` | `bd747eff8f531ba4c698c4ad87fa52e7a8fa631594e49eb3eccbd2ec5c695685` | `onr5613-full_appendage_deckhous_mergedR.igs` (scaled to $L_{wl}=1000$ units; multiply by `3.147/1000` for IIHR model scale; includes skeg, bilge keels, twin shafts/struts/rudders, deckhouse) |
| **USNA N15 Double-Stepped Planing Hull** | `~/.cache/laminate-physics/cad/usna_n15/N15_model.stl` | `https://zenodo.org/records/23017862/files/N15_model.stl` (CC-BY-4.0) | `93313e08d5a83af886154bde43eda35638344f18651526613699980fd66e7ce6` | Watertight binary STL, 106,012 triangles, model scale in metres ($L=1.5598\text{ m}, B=0.3373\text{ m}, D=0.1942\text{ m}$), 2 ventilated steps & spray rails |

Additionally, all **61 CC0 DSYHS IGES files** (`SYSSER01_surface.igs` through `SYSSER50+`, plus `StandardKeel.igs` and `StandardRudder.igs`) are present inside `~/.cache/laminate-physics/cad/dsyhs/dsyhs_geometries_igs.zip` (SHA-256 `98b9c9cab3874105ba52f27a5851fe0a9bc9aba15d926bcdd4750e42f80bf629`) — any additional Sysser hull can be added to `scripts/bake_cad_bricks.py` in 5 lines using its `tc0` and `volc0` from [`dsyhs_yachts.json`](dsyhs_yachts.json).

---

## 4. Additional Notable Towing-Tank Literature (Paywalled / On-Request Datasets)

The following high-value empirical studies were catalogued during the literature survey; their primary papers or CAD/EFD archives require institutional access or direct author request and were therefore not redistributed here:

1. **Delft 372 Catamaran** — van 't Veer (1998), TU Delft Report 1129; Broglia et al. (2014), *Ocean Engineering* 84:76–88 (calm resistance, wave cuts, and head-wave seakeeping of a fast round-bilge catamaran; IGES distributed on request by CNR-INM / TU Delft).
2. **Naples Systematic Series (NSS)** — De Luca & Pensa (2017), *Ocean Engineering* 139:205–219 (5 hard-chine warped planing hulls C1–C5 with calm resistance, trim, sinkage, and spray-rail variants; lines plans published in journal figures).
3. **USNA High-Speed Deep-V Planing Hull (Generic Prismatic Planing Hull, GPPH)** — Judge et al. (2020), *Ocean Engineering* 217:107962 (USNA 380 ft tank regular/irregular wave slamming & 6-DOF kinematics; data hosted on Navy/ONR request).
4. **Southampton High-Speed Stepped Planing Series (C1–C4)** — Taunton, Hudson & Shenoi (2010, 2011), *Trans. RINA IJSMT* 152/153 (unstepped C1, single-step C2, double-step C3/C4; high-speed towing tank up to $C_V = 7.1$).
5. **Racing Shell / Single Scull (Very High $L/B \approx 28$)** — Day, Campbell, Clelland & Cichowicz (2011), *Proc. IMechE Part M* 225:15–29 (Strathclyde Kelvin Hydrodynamics Lab steady & unsteady surge towing-tank tests).
6. **Submerged Hydrofoil Wave Breaking & Ventilation** — Duncan (1983), *JFM* 126:507–520 (summary in `literature_validation.json`); Harwood, Young & Ceccio (2016), *JFM* 800:5–56 (University of Michigan surface-piercing hydrofoil ventilation regimes, summary in `literature_validation.json`).
7. **Walker et al. (2024) Full 702-Run DSYHS EFD Archive** — 4TU.ResearchData DOI `10.4121/b4bfbbaf-63e9-4d37-8b88-5cb56be1ba2e` (archived locally in MATLAB 7.3/HDF5 `dyshs/data.mat`, SHA-256 recorded in `dsyhs_yachts.json`; install `h5py` or `scipy`/MATLAB to unpack the full upright + heeled + leeway appended-hull matrix beyond the 308 UCI upright runs already extracted).
