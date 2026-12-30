# Calibration vs. Blind Validation Manifest & Model Parameter Provenance Ledger

This manifest enforces **Calibration vs. Validation independence** across `laminate-physics`, following **Oberkampf & Trucano (2002)** (*Verification and Validation in Computational Fluid Dynamics*, SAND2002-0529 / *Prog. Aerosp. Sci.* 38(3):209–272, §4.1.2, §4.3 Guideline 4, and §4.6). The machine-readable companion is [`CALIBRATION_MANIFEST.json`](CALIBRATION_MANIFEST.json).

---

## 1. Contributor Independence Rule

> **Hard separation rule (codified in `AGENTS.md` and `validation/README.md`):**
> - **`calibration_dev`** datasets were used during solver development, closure selection, or parameter tuning. Good agreement on `calibration_dev` confirms fit and regression stability, **not** independent predictive accuracy.
> - **`blind_validation`** datasets are **frozen-parameter held-out experimental benchmarks**. No solver constant, turbulence/cavitation coefficient, wall-function cap, GCIBM smoothing width ($\epsilon_{\text{sdf}}$), transom threshold, or grid-placement parameter may be tuned against a `blind_validation` case.
> - **Permanent reclassification rule:** If a `blind_validation` dataset is ever used to tune a model parameter or select a closure switch, it **must be permanently reclassified to `calibration_dev`** in [`CALIBRATION_MANIFEST.json`](CALIBRATION_MANIFEST.json), this document, and [`scripts/scorecard_suites.py`](../scripts/scorecard_suites.py) in the same PR (audited automatically by `python3 scripts/scorecard.py check`, which also fails if any ledger entry's `informed_by_datasets` cites a `blind_validation` dataset).

---

## 2. Model Parameter & Closure Provenance Ledger

Every empirically calibrated constant or closure parameter across active `.lam` / `.lay` solvers is documented below with its source (published literature vs. Laminate-specific tuning) and the datasets that informed it:

| Model / Mechanism | Source File(s) | Key Constants | Origin | Published Citation | Laminate-Specific Tuning & Informing Datasets |
|---|---|---|---|---|---|
| **Menter (2003) `k-ω SST`** | `stdlib/turbulence.lam` | $\beta^*=0.09, a_1=0.31, \kappa=0.41, \sigma_{k1}=0.85, \sigma_{k2}=1.0, \sigma_{\omega 1}=0.5, \sigma_{\omega 2}=0.856, \beta_1=0.075, \beta_2=0.0828, \gamma_1=5/9, \gamma_2=0.44$ | Published | Menter, Kuntz & Langtry (2003) | None (exact published constants) |
| **Spalart–Allmaras (1994) `SA`** | `stdlib/turbulence.lam`, `lam_interfoam/interfoam.lam`, `lam_seakeeping/seakeeping.lam` | $c_{b1}=0.1355, c_{b2}=0.622, \sigma=2/3, \kappa=0.41, c_{w2}=0.3, c_{w3}=2, c_{v1}=7.1$ | Published | Spalart & Allmaras (1994) | Published SA constants with Egorov free-surface damping (`journee_1992_wigley.json`, `hummingbird_openfoam.json`) |
| **Larsen–Fuhrman Wave Limiter** | `stdlib/turbulence.lam`, `lam_interfoam/interfoam.lam`, `lam_seakeeping/seakeeping.lam` | $\lambda_2 = 0.05$ | Published | Larsen & Fuhrman (2018, *JFM* 853, Eq. 3.9) | Exact published default $\lambda_2=0.05$; checked on 60 s waves, `hummingbird_openfoam.json`, `dtmb5415_roll_decay_pmm.json` |
| **Egorov Free-Surface Damping** | `stdlib/turbulence.lam`, `lam_interfoam/interfoam.lam`, `lam_seakeeping/seakeeping.lam` | $B = 100$, $\omega_{\text{fs,cap}} = 10^4\text{ s}^{-1}$; $4.0\Delta x^2$ (`k-ω SST` & LES), $0.5\Delta x^2$ (SA-only in `interfoam.lam`), $0.125$ on index-space $|\nabla_{\text{idx}}\alpha|^2$ (uniform `seakeeping.lam`) | Published + Laminate tuning | Egorov et al. (2004, EVOL-ECORA-D07) | Published $B=100$ with Patankar cap & interface-width scaling informed by 60 s wave retention, `journee_1992_wigley.json`, `hummingbird_openfoam.json` |
| **Spalding Equilibrium Wall Law & LBM Slip Cap** | `stdlib/turbulence.lam`, `stdlib/lbm.lam` | $\kappa = 0.41, E = 9.8$; LBM passive slip cap $\min(0.95|u_{\tan}|, u_{\tan,1}, 0.25)$, $\nu_{t,\text{wall}} \le 0.12$ | Published + Laminate tuning | Spalding (1961); OpenFOAM `nutUSpaldingWallFunction`; Malaspinas & Sagaut (2014) | Standard $\kappa, E$; passive LBM slip cap tuned to guarantee $C_D > 0$ on convex SDF foils (`naca0012_ladson_tmr.json`) |
| **Vreman & WALE LES SGS** | `stdlib/turbulence.lam`, `lam_les/les.lam`, `lam_interfoam/interfoam.lam` | $c_{\text{Vreman}} = 0.036$ ($C_S=0.12$), $c_{\text{WALE}} = 0.105625$ ($C_w=0.325$), $\sigma_{\text{HRR}}=0.98$ | Published | Vreman (2004); Nicoud & Ducros (1999) | Exact published constants; verified vs. 256³ spectral DNS TGV |
| **Sharp GCIBM, `if6FluidCurvWallP` & CFL-Adaptive VOF** | `lam_interfoam/interfoam.lam`, `lam_seakeeping/seakeeping.lam`, `scripts/validate_seakeeping_journee.py`, `scripts/validate_viscous_hydrofoil.py` | $\epsilon_{\text{sdf}} = 0.60\,\Delta x$, $\gamma = 1.0$, $u_{\text{cap}} = 2.5\,\Delta x/\Delta t$, `co3d` ramp `0.65`, `if6FluidCurvWallP` ($k_\phi \le 0.36$, $\phi \le 0.80\,d_{\text{wall}}$, $w_{\text{stag}}=0.75$, $(-n_{C,\text{ax}})^4$) | Laminate calibrated | Laminate v2 Issues #174, #196, #202, PR #230 | Developed against `naca0012_ladson_tmr.json`, `zarruk_2014_amc_naca0009.json`, `darpa_suboff.json`, `journee_1992_wigley.json`, MARIN dam break, `hummingbird_openfoam.json` |
| **HullWave Wet-to-Dry Transom Model** | `lam_hullwave/hullwave_surface.lay`, `scripts/validate_hullwave_surface.py` | $C_{p,\text{base}} = -0.14$ (`hullwave_surface.lay`), Doctors smoothstep $F_{r,T} \in [1.5, 2.5]$ (`validate_hullwave_surface.py:transom_dry_frac_doctors`) | Published + Laminate tuning | Doctors (2003); Maki et al. (2006); Hoerner (1965) | Transition interval & base suction calibrated against `athena_5365.json`, `athena_5365_compendium_2007.json`, `southampton_npl_r71.json` |
| **Catamaran Tunnel Interference $\beta(s/L)$** | `scripts/validate_hullwave_surface.py` | $\beta(s/L) = 1 + 0.22 / \max(s/L, 0.15)$ | Published + Laminate tuning | Insel & Molland (1992); Molland et al. (1994); PR #226 | Viscous tunnel-interference multiplier calibrated against `southampton_npl_r71.json` ($s/L = 0.2\text{–}0.5$) |
| **Kato–Ikeda + Bilge-Keel Roll Damping** | `stdlib/roll_damping.lam` | Standard Ikeda (1978) / ITTC 7.5-02-07-04.5 polynomial coefficients | Published | Kato (1958); Ikeda, Himeno & Tanaka (1978); ITTC 7.5-02-07-04.5 | Published formulas implemented verbatim; verified with $B_W$ excluded against `dtmb5415_roll_decay_pmm.json` |
| **Opt-In Sectional Vertical Cross-Flow Eddy Damping** | `stdlib/roll_damping.lam`, `scripts/roll_damping.py`, `scripts/validate_hullwave_surface.py` | $C_{Dz} = 1.2\,f_1(\sigma)\,\max(1 - 0.55\,r/D, 0)^2 \in [0, 1.20]$, $c_{\text{speed}} = 0.70$ | Published + Laminate tuning | Faltinsen (1990); Ikeda, Himeno & Tanaka (1978) | Opt-in viscous vertical/pitch cross-flow eddy closure (default off; $B_W$ excluded via `VerticalForceLedger`; zero blind-validation tuning) |
| **Schnerr–Sauer + Reboud Cavitation** | `stdlib/vof.lam`, `lam_interfoam/interfoam.lam` | $n_0 \sim 10^{11}\text{ m}^{-3}$, $\alpha_{\text{nuc}} = 5\times 10^{-4}$, Reboud $n = 10$ | Published | Schnerr & Sauer (2001); Reboud et al. (1998) | Exact published constants; verified on $-C_p = \sigma$ pinning; zero EFD tuning |

---

## 3. Calibration vs. Held-Out Blind Validation Split (All 36 Literature Datasets)

Summary across all **36** structured datasets in [`validation/literature/`](literature/CATALOG.md):
- **`calibration_dev`:** **11** datasets (honestly tagged because they informed closure/GCIBM/transom/basin development).
- **`blind_validation`:** **22** datasets (frozen-parameter held-out empirical benchmarks spanning **every active solver class**: `lam_hydro`, `lam_hullwave`, `lam_interfoam`, `lam_seakeeping`, `strip`, and propulsion).
- **`verification_or_forcing`:** **3** datasets (`hulme_1982_hemisphere.json`, `hummingbird_openfoam.json`, `ace_full_scale_sea_state.json`).

### Held-Out `blind_validation` Coverage by Active Solver Class

| Active Solver Class | Scored `blind_validation` Benchmarks in `SCORECARD.md` | Additional Held-Out / Unscored Archives |
|---|---|---|
| **`lam_hydro`** | Series 60 $C_B=0.60$, Fridsma A, DSYHS Sysser 01/16/19/20 hydrostatics (`lit_potential`) | `series64_5s.json` (untouched) |
| **`lam_hullwave`** | KCS Case 2.10 (`hullwave_cad_seakeeping`; note DTMB 5512 roll period is `calibration_dev`), Catamaran Hull Vane HV0–HV8 (`hullwave_foiling_efd`; note `wadlin1955.*` is `REF_ANALYTIC` code verification), NASA TP-3151 NACA 0015 & Molland NACA 0020 VLM (`lit_pass2`), Series 60 & DSYHS (`lit_potential`) | `series64_yeh1965.json` (untouched); `dsyhs_raw_added_resistance.json` (Sysser 01/16 exercised untuned in status-only `roll_hulme`, Sysser 19/20 untouched) |
| **`lam_interfoam`** | Glasgow SWATH 1 & 3 (`lit_pass2`: 16/16 met), Open-water ship hulls KCS/DTC/KVLCC2/Series 60/DSYHS 01/Fridsma A (`lit_viscous`), Martin & Moyce dam break (`interfoam_dambreak`) | `harwood_2016_ventilation.json` (untouched), `wedge_slamming_drop_tests.json` (untouched) |
| **`lam_seakeeping` & `strip`** | ITTC S-175 & Journée STF strip theory (`strip`), KCS Case 2.10 / S-175 / Fridsma A waves (`lit_viscous`), ONRT 5613 & DTMB Series 62 (`lit_pass2`, `stretched_grid`) | `s175_modern_extreme_waves.json` (untouched), `usna_n15_stepped_planing.json` (VPMM pending) |
| **Propulsion (`self_propulsion` / `prop_vlm`)** | Tokyo 2015 JBC Case 1.5a self-propulsion (`self_propulsion`: 2/2 met) | `pptc_vp1304_propeller.json`, `dtnsrdc_cpp_4837_4739_4402.json` (untouched), `wageningen_b_series.json` (untouched) |

See [`CALIBRATION_MANIFEST.json`](CALIBRATION_MANIFEST.json) for the complete 36-dataset table with per-dataset rationales, and [`SCORECARD.md`](SCORECARD.md) for live `blind_validation` vs. `calibration_dev` target-met statistics.
