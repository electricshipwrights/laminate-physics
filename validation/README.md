# Laminate Physics — Hydrodynamic Literature & Analytic Validation Suite

Independent physical validation reference data, deterministic fixed-grid panel meshes, recorded baseline constants, and automated verification runner ([`scripts/run_validation.py`](../scripts/run_validation.py)) supporting the Laminate v2 adoption gates (**M1**, and reference data for **M2 / V1 / S1 / U1**).

## Repository Visibility & Provenance Policy

Because `electricshipwrights/laminate-physics` is a **public** repository, only **published factual literature tables with academic citations** and **analytical / public-offset parametric hulls** are stored here:

| Path | Source & Citation | Terms / Status |
|---|---|---|
| [`literature/literature_validation.json`](literature/literature_validation.json) | Kajitani et al. (1983, 17th ITTC), Molland, Wellicome & Couser (1994, Report 71), Duncan (1983, *JFM* 126), Wadlin et al. (1955, NACA Rep. 1232), Abbott & von Doenhoff (1959, NACA TR 824), Hoerner (1965), Harwood et al. (2016), and published EFD tables for DTMB 5415, KCS, JBC, DTC, and DSYHS Sysser 1/16/19/20 | Factual published data with citations |
| [`literature/athena_5365.json`](literature/athena_5365.json) | Jenkins (1984), DTNSRDC-84/024, R/V Athena Model 5365 | Factual published data with citation |
| [`literature/series64_5s.json`](literature/series64_5s.json) | Wellicome, Molland, Cic & Taunton (1999), Ship Science Report 106, Series 64 Model 5s | Factual published data with citation |
| [`literature/southampton_npl_r71.json`](literature/southampton_npl_r71.json) | Molland, Wellicome & Couser (1994), Ship Science Report 71, 10-model Southampton NPL Catamaran Series (`3b`–`6c`) | Factual published data with citation |
| [`meshes/wigley_thin_michell.json`](meshes/wigley_thin_michell.json) | Analytical Wigley parabolic hull ($L=10\text{ m}, B/L=0.02, T=0.625\text{ m}$, `48×14` cosine grid, 672 panels) | Generated via [`scripts/gen_validation_meshes.py`](../scripts/gen_validation_meshes.py) |
| [`meshes/wigley_kajitani.json`](meshes/wigley_kajitani.json) | Analytical Standard Wigley hull ($L=2.5\text{ m}, L/B=10, B/T=1.6$, `36×12`, 432 panels) | Generated via [`scripts/gen_validation_meshes.py`](../scripts/gen_validation_meshes.py) |
| [`meshes/wigley_catamaran.json`](meshes/wigley_catamaran.json) | Analytical Wigley Catamaran ($L=1.8\text{ m}$, `mono` + $S/L \in \{0.2, 0.3, 0.4\}$, `28×8`) | Generated via [`scripts/gen_validation_meshes.py`](../scripts/gen_validation_meshes.py) |
| [`meshes/npl4b_catamaran.json`](meshes/npl4b_catamaran.json) | Digitized Southampton NPL Model 4b ($L=1.6\text{ m}$, `mono` + $S/L \in \{0.2, 0.3, 0.4, 0.5\}$, `28×9` + transom cap) | Generated from `southampton_npl_r71.json` |
| [`baselines.json`](baselines.json) | Recorded static solver baselines & roadmap gate thresholds (**G2, G4, M1**, plus **M2/V1/S1/U1** targets) | Static reference constants |

**Explicitly excluded from this public repository:**
- Third-party CAD/EFD downloads whose redistribution terms are unconfirmed (DTMB 5415/5512, KCS, JBC, DTC STEP models, Eppler E817 coordinates, IIHR/Stern Lab EFD archives). SDF bricks of the KCS, JBC and DTMB 5415 hulls can be baked locally from the workshops' own downloads with [`scripts/bake_cad_bricks.py`](../scripts/bake_cad_bricks.py) (see [`bricks/README.md`](bricks/README.md)); nothing downloaded is committed.
- Private craft design geometries and proprietary OpenFOAM CFD cases.

---

## Running the Validation Suite

```bash
# Full Phase 1 (M1) validation on both 64-bit C99 oracle and live Apple Silicon Metal GPU
python3 scripts/run_validation.py

# 64-bit C99 oracle only (e.g., headless/Linux CI)
python3 scripts/run_validation.py --backend c

# Run targeted subset(s): analytic, hydro, kochin, ad
python3 scripts/run_validation.py --only analytic,hydro

# Full Phase 2 (M2) Free-Surface Rankine BEM & Coupled Sinkage-Trim Equilibrium validation
# Enforces `future_phase_gates.M2_rankine_fs` AND `m2_regression_bounds` from `validation/baselines.json`
# Exit codes: 2 on regression vs recorded baseline bounds, 1 on roadmap-gate gap only, 0 on all pass
python3 scripts/validate_rankine_m2.py
python3 scripts/validate_rankine_m2.py --mode regression   # CI regression-only gate (0 if no regressions, 2 on regression)
python3 scripts/validate_rankine_m2.py --backend metal --only kelvin,wigley

# 3D Cut-Cell SDFBrick Wave Solver validation (`future_phase_gates.W1_wave_ib` in `validation/baselines.json`)
# Runs all 7 benchmarks including `eq` by default; fails if baked bricks for benchmarks 4-7 are absent unless `--skip-missing-bricks` is passed
python3 scripts/validate_wave_ib.py
python3 scripts/validate_wave_ib.py --only michell,kajitani,cat --skip-missing-bricks

# Score recorded GPU results (VOF, LES, interfoam, seakeeping) against `future_phase_gates` in `validation/baselines.json`.
# Runs no solver: re-run the benchmark scripts first, or it scores the checked-in result JSONs, some of which are archived.
# Exit codes: 1 if any target is missed, 2 if results cannot be read, 0 if all targets are met
python3 scripts/check_validation_targets.py

# Regenerate the 4 fixed-grid validation meshes deterministically
python3 scripts/gen_validation_meshes.py
```

---

## Phase 1 (M1) Verification Scorecard (`scripts/run_validation.py`)

Measured with Laminate v2 (`lam` C99 64-bit oracle + Apple Silicon Metal `df64`/`f32`, strict `MTLMathModeSafe`). The **Reference Type** column explicitly separates independent exact/literature truth from port-regression checks against Chine's recorded Kochin baseline:

| ID | Benchmark | Reference Type | Kernels | Accuracy / Gate Check (C99) | Metal vs C99 Parity (G2) |
|---|---|---|---|---|---|
| **A1** | Single-panel exact Kochin Fourier–Laplace integral | Independent exact | `k1_quad_gauss9`, `k3_kochin_spectrum` | `3.25e-8` (gate `< 1e-7`, 3×3 GL order) | `1.22e-13` (`df64`) |
| **A2** | Single-panel exact Hess–Smith / Katz–Plotkin square $B, C$ | Independent exact | `f7_quad_1img` | Near-field `7.45e-14` (`< 1e-11`); far-field `1.11e-3` (`< 2e-3`, $O(a^2/h^2)$ blend) | `5.74e-7` (`f32`) |
| **A3** | Method-of-Images analytic BCs (rigid lid, $\phi=0$ free surface, $y$-symmetry) | Independent exact | `f2_katz_plotkin_4img` | On-axis lid `1.91e-16`, FS `1.46e-15`; off-axis $\phi_{\text{fs}}(0)=3.47\text{e-}18$, $\partial_z\phi_{\text{lid}}(0)=1.73\text{e-}14$, $y$-sym `0.00` | `f32` (`< 5e-6`) |
| **A4** | Extreme G2 geometries (near-waterline, `AR=50` foil, transom corner) | Numerical robustness | `f7_quad_1img` | `fault = 0x0`, finite outputs | `1.08e-7`–`2.41e-6` (`f32`) |
| **H1** | Analytical Wigley hydrostatics ($V, z_{CB}, BM_L$, $S=101$, 7-vertex section) | Independent exact (polygon-exact) | `m1_hull_hydro_bml` | `1.00e-4` ($V$), `9.61e-8` ($z_{CB}$), `6.71e-5` ($BM_L$) vs 7-vtx polygon exact (`2.7006 m³`); `2.7003` vs smooth analytical `2.7778 m³` (`-2.78%` from 7-vtx section discretization) | `5.26e-7` (`df64`) |
| **H2** | Scribanti (1904) wall-sided box barge ($V, z_{CB}, BM_L, GZ(5^\circ\text{–}25^\circ)$) | Independent exact | `m1_hull_hydro_bml`, `g5_batch_2dof_eq` | `0.00` (`m1`); `2.69e-16` (`g5` GZ, gate `< 1e-4`) | `8.89e-10` (`df64`) |
| **H3** | Southampton NPL 10-model series (`3b`–`6c`) $C_B$ & slenderness | Independent literature (Report 71) | `m1_hull_hydro_bml` | `2.02%` ($C_B$, gate `< 4%`), `0.97%` ($L/\nabla^{1/3}$, gate `< 1.5%`) | `df64` |
| **K1** | Thin Wigley ($B/L=0.02$) vs exact Michell (1898) integral (6 $F_n$) | Independent exact | `k1_quad_gauss9`, `k4_wave_resistance` | **`0.380%`** max (`-0.380%` to `+0.040%`, gate `<= 0.60%`) | `3.49e-14` (`df64`) |
| **K2** | Standard Wigley ($L=2.5\text{ m}$) vs Kajitani et al. (1983) / ITTC | Port-regression vs Chine + EFD trend | `k1_quad_gauss9`, `k4_wave_resistance` | `1.062%` max vs Chine baseline (gate `<= 2.0%`); hump/hollow ordering pass; thin-ship EFD ratio `0.91–1.48×` | `3.79e-14` (`df64`) |
| **K3** | Wigley Catamaran interference $\tau$ (Insel & Molland 1992 geometry, 15 cases) | Port-regression vs Chine | `k1_quad_gauss9`, `k4_wave_resistance` | `0.043%` max vs Chine baseline (gate `<= 0.50%`, all 15 match to 3 decimals) | `1.12e-14` (`df64`) |
| **K4** | Digitized Southampton NPL 4b Catamaran sweep (Report 71, 5 cases) | Port-regression vs Chine + EFD (Report 71) | `k1_quad_gauss9`, `k4_wave_resistance` | `1.865%` max vs Chine (gate `<= 2.0%`); **`10.31%`** max vs EFD (gate `<= 15.0%`: `-2.83%` s0.2, `+6.32%` s0.3, `+10.31%` s0.4, `+5.82%` s0.5, `-1.26%` $F_n=0.80$) | `7.24e-15` (`df64`) |
| **AD1** | Thin Wigley end-to-end mesh wave-drag & 8,064-coord reverse AD | Self-consistency + central FD | `kochinMeshRw`, `ad0`/`ad1`/`ad2` | `0.00` primal parity vs `k4`; `5.07e-7` central-FD max rel (gate `< 1e-5`) | `9.04e-15` / `6.04e-11` (`df64`) |

---

## Phase 2 (M2) Verification Scorecard (`scripts/validate_rankine_m2.py`)

`scripts/validate_rankine_m2.py` reads and enforces both the roadmap gates in `validation/baselines.json` (`future_phase_gates.M2_rankine_fs`) and tighter per-point regression bounds (`m2_regression_bounds`), distinguishing new regressions (exit `2`) from known gaps to the roadmap gates (exit `1`, or exit `0` under `--mode regression`). Measured on 64-bit C99 against current sources (overall status: **FAIL — 16 roadmap gate gaps, 0 regressions**):

| ID | Benchmark | Recorded Gate (`baselines.json`) | Measured Result (64-bit C99) | Gate Status |
|---|---|---|---|---|
| **M2-1** | Lord Kelvin (1887) 3D ship-wave dispersion & bow/midship signature ($L=4\text{ m}$, `M=1,088`) | $\lambda$ rel err `<= 3.0%` | $F_n=0.289$: `2.40%` (`PASS`); $F_n=0.354$: `3.40%` (`GAP`); bow crest `+28.5/+37.4 mm`, midship trough `-14.0/-26.2 mm` | **FAIL** (1/2) |
| **M2-2** | Kajitani et al. (1983) / 17th ITTC Wigley wave resistance ($L=2.5\text{ m}$, 6 $F_n$, `M=784`) | $C_w$ vs EFD `<= 15.0%` / pt | $C_w \times 10^3 = 0.693 \to 2.234$ (`0.673–0.855×` EFD; rel err `14.51%`–`32.72%`; only $F_n=0.354$ within 15%), squat `-13.3..-43.3 N` | **FAIL** (5/6) |
| **M2-3** | Lamb (1932) / Duncan (1983) submerged NACA0012 trailing wave train ($h/c=1.034$) | $\lambda \le 3.0\%$, amplitude $\le 10.0\%$ (2D Lamb ref) | $\lambda=0.4094$ vs $0.4101\text{ m}$ (`0.15%`, `PASS`); 3D centerline $A=2.207\text{ mm}$ vs 2D infinite-span Lamb $3.143\text{ mm}$ (`29.79%`, `GAP` — includes known 3D lateral-spreading offset vs 2D reference) | **FAIL** (amp) |
| **M2-4** | Southampton NPL 4b Catamaran multi-block interference $\tau(S/L)$ at $F_n=0.50$ (Report 71) | $\tau$ vs EFD `<= 10.0%` / pt | `s0.2`: `1.359` vs `1.563` (`13.04%`, `GAP`); `s0.3`: `1.396` vs `1.423` (`1.91%`, `PASS`); `s0.4`: `1.163` vs `1.285` (`9.49%`, `PASS`); `s0.5`: `1.001` vs `1.221` (`18.05%`, `GAP`) | **FAIL** (2/4) |
| **M2-5** | R/V Athena Model 5365 (Jenkins 1984) hydrostatics & Rankine resistance/trim | $C_T$ vs EFD `<= 2.0%` / pt | Hydrostatics `PASS` ($C_{b,\text{mid}}=0.4632$ vs $0.4775$, `2.99%`; `m2` equilibrium state `(zwl=9.6e-14, theta=2.6e-14, GZ=-2.1e-18)`); $C_T$ err `34.95%` ($F_n=0.28$), `15.81%` ($0.48$), `14.70%` ($0.65$); trim `-0.061° -> +1.139°` vs EFD `+0.069° -> +2.017°` | **FAIL** (3/3 $C_T$) |
| **M2-6** | Series 64 Model 5s (Wellicome et al. 1999, Report 106) coupled sinkage–trim equilibrium | Trim vs EFD `<= 0.05°` / pt | Coupled `m2` sinkage: `+3.61%`, `-1.14%`, `-9.31%`, `-8.35% T` vs EFD `+1.80%`, `+6.76%`, `+6.86%`, `+6.03% T` (wrong sign at 3/4 speeds; no recorded sinkage gate, regression-bounded); `m2` trim `-0.068°`, `+0.300°`, `+0.681°`, `+0.583°` vs EFD `+0.499°`, `+1.254°`, `+1.468°`, `+1.684°` (`|dTrim| = 0.567°–1.101°`); `r5` at $F_n=0.30$: sink `+1.84% T`, trim `-0.054°` | **FAIL** (4/4 trim) |
