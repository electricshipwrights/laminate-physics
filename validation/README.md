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
python3 scripts/validate_rankine_m2.py
python3 scripts/validate_rankine_m2.py --backend metal --only kelvin,wigley

# Regenerate the 4 fixed-grid validation meshes deterministically
python3 scripts/gen_validation_meshes.py
```

---

## Phase 1 (M1) Verification Scorecard

Measured with Laminate v2 (`lam` C99 64-bit oracle + live Apple M1 Metal `df64`/`f32`, strict `MTLMathModeSafe`):

| ID | Benchmark | Kernels | Accuracy vs Exact / Literature | Metal vs C99 Parity (G2) |
|---|---|---|---|---|
| **A1** | Single-panel exact Kochin Fourier–Laplace integral | `k1_quad_gauss9`, `k3_kochin_spectrum` | `3.25e-8` (3×3 Gauss–Legendre exact order) | `1.22e-13` (`df64`) |
| **A2** | Single-panel exact Hess–Smith / Katz–Plotkin square $B, C$ | `f7_quad_1img` | Near-field `7.35e-14`; far-field `1.11e-3` ($O(a^2/h^2)$ blend) | `5.74e-7` (`f32`) |
| **A3** | Wieselsberger rigid-lid / zero-potential free-surface duality | `f2_katz_plotkin_4img` | `0.00` (C99) / `2.06e-8` (Metal) | `2.06e-8` (`f32`) |
| **A4** | Extreme G2 geometries (near-waterline, `AR=50` foil, transom corner) | `f7_quad_1img` | `fault = 0x0` (G6) | `1.08e-7`–`2.41e-6` (`f32`) |
| **H1** | Analytical Wigley hydrostatics ($V, z_{CB}, BM_L$, $S=101$) | `m1_hull_hydro_bml` | `1.00e-4` ($V$), `9.61e-8` ($z_{CB}$), `6.71e-5` ($BM_L$) | `5.26e-7` (`df64`) |
| **H2** | Scribanti (1904) wall-sided box barge ($V, z_{CB}, BM_L, GZ(5^\circ\text{–}25^\circ)$) | `m1_hull_hydro_bml`, `g5_batch_2dof_eq` | `2.69e-16` (C99) / `4.84e-14` (Metal) | `8.89e-10` (`df64`) |
| **H3** | Southampton NPL 10-model series (`3b`–`6c`) $C_B$ & slenderness | `m1_hull_hydro_bml` | `2.02%` ($C_B$), `0.97%` ($L/\nabla^{1/3}$) | `df64` |
| **K1** | Thin Wigley ($B/L=0.02$) vs exact Michell (1898) integral (6 $F_n$) | `k1_quad_gauss9`, `k4_wave_resistance` | **`0.380%`** max (`-0.38%` to `+0.04%`, gate `<= 0.60%`) | `3.49e-14` (`df64`) |
| **K2** | Standard Wigley ($L=2.5\text{ m}$) vs Kajitani et al. (1983) / ITTC | `k1_quad_gauss9`, `k4_wave_resistance` | Hump/hollow exact, `1.06%` vs recorded baseline | `3.79e-14` (`df64`) |
| **K3** | Wigley Catamaran interference $\tau$ (Insel & Molland 1992, 15 cases) | `k1_quad_gauss9`, `k4_wave_resistance` | **`0.043%`** max vs baseline (gate `<= 0.50%`, all 15 match to 3 decimals) | `1.12e-14` (`df64`) |
| **K4** | Exact Digitized Southampton NPL 4b Catamaran sweep (Report 71) | `k1_quad_gauss9`, `k4_wave_resistance` | Monotonic decay `1.519 > 1.513 > 1.418 > 1.292 > 1.0` | `7.24e-15` (`df64`) |
| **AD1** | Thin Wigley end-to-end mesh wave-drag & 8,064-coord reverse AD | `kochinMeshRw`, `ad0`/`ad1`/`ad2` | `0.00` primal parity; `5.07e-7` central-FD max rel | `9.04e-15` / `6.04e-11` (`df64`) |

---

## Phase 2 (M2) Verification Scorecard (`scripts/validate_rankine_m2.py`)

Measured with Laminate v2 (`lam_rankine/rankine.lay` + `lam_hydro/hydrostatics.lay`, 64-bit C99 oracle + live Apple Silicon Metal `df64`):

| ID | Benchmark | Kernels | Accuracy vs Exact / Literature | Metal vs C99 Parity (G2) |
|---|---|---|---|---|
| **M2-1** | Lord Kelvin (1887) 3D ship-wave dispersion & bow/midship signature ($L=4\text{ m}$, `M=1,088`) | `r2_build_dawson_block`, `r3_rankine_fs_solve` | `2.40%` ($F_n=0.289$), `3.40%` ($F_n=0.354$); bow crest `+28.5/+37.4 mm`, midship trough `-14.0/-26.2 mm` | **`7.55e-14`** (`df64`) |
| **M2-2** | Kajitani et al. (1983) / 17th ITTC Wigley wave resistance ($L=2.5\text{ m}$, 6 $F_n$, `M=784`) | `r2_build_dawson_block`, `r4_rankine_fs_loads` | Full hump–hollow $C_w \times 10^3 = 0.693 \to 2.234$ (`0.67–0.86×` EFD), squat `-13.3..-43.3 N` | **`2.32e-14`** (`df64`) |
| **M2-3** | Lamb (1932) / Duncan (1983) submerged NACA0012 trailing wave train ($h/c=1.034$) | `r2_build_dawson_block`, `r3_rankine_fs_solve` | **`0.15%`** dispersion ($\lambda=0.4094$ vs $0.4101\text{ m}$), 3D $A=2.207\text{ mm}$ vs 2D Lamb $3.143\text{ mm}$ | `df64` |
| **M2-4** | Southampton NPL 4b Catamaran multi-block interference $\tau(S/L)$ at $F_n=0.50$ (Report 71) | `r2_build_dawson_block`, `r4_rankine_fs_loads` | **`1.91%`** at $S/L=0.3$ (`1.396` vs `1.423`), **`9.49%`** at $S/L=0.4$ (`1.163` vs `1.285`) | `df64` |
| **M2-5** | R/V Athena Model 5365 (Jenkins 1984) hydrostatics & bow-up trim transition | `m1`, `m2_hull_equilibrium`, `r4`, `r5_rankine_equilibrium` | `m2` converges to `9.6e-14`; bow-up trim `-0.023° -> +1.362°`; `r5` converges at $F_n=0.28$ | `df64` |
| **M2-6** | Series 64 Model 5s (Wellicome et al. 1999, Report 106) coupled sinkage–trim equilibrium | `m1`, `m2_hull_equilibrium`, `r4`, `r5_rankine_equilibrium` | `r5` sinkage `+1.84% T` vs EFD `+1.80% T` (`2.2%`); `m2` bow-up trim `-0.036° -> +0.825°` | `df64` |
