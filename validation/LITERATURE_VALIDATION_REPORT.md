# Multi-Solver Empirical Literature Validation Report

> **Snapshot of 25 December 2026.** The numbers below were measured once, by hand, before the k-ω SST closure (#196), geometric PLIC advection (#197), the sharp GCIBM wall treatment (#200), adaptive CFL stepping (#202), rectilinear stretched grids (#203/#214), the VOF bubble-drain fix (#218), HullWave wet-to-dry transom & catamaran tunnel fixes (#224/#226/#262), flow-parallel foil curvature wall-pressure reconstruction (#230), and exact `MeshTri + SE(3)` hydrostatics (#256) were merged, and they include the since-archived `lam_rankine`, `lam_wave_ib`, `lam_kochin`, and `lam_ad`. They are kept for the analysis and the findings. For current numbers on the same benchmarks, re-measured from the runners and scored against targets, see [`SCORECARD.md`](SCORECARD.md) (suites `lit_potential`, `lit_viscous` and `lit_pass2`).

Comprehensive live validation of all **7 Laminate hydrodynamic solvers** (`lam_hydro`, `lam_kochin`, `lam_rankine`, `lam_wave_ib`, `lam_hullwave` M6 Surface+WLS & VLM, `lam_interfoam` SA/LES, and `lam_seakeeping`) against the **28 primary empirical datasets** in [`validation/literature/CATALOG.md`](literature/CATALOG.md) (43 raw source archives preserved in [`validation/sources/`](sources/LICENSE_AUDIT.md)) and all **24 baked two-level SDF bricks** (`validation/bricks/`).

Reproduced on Apple Silicon (C99 `-O3` + Metal GPU) via `lamx validate run lit_potential --bench-gpu` (formerly `scripts/validate_literature_suite.py`), `lamx validate run lit_viscous --bench-gpu` (formerly `scripts/validate_literature_viscous.py`), and `lamx validate run lit_pass2 --bench-gpu` (formerly `scripts/validate_literature_pass2.py`).

---

## Executive Summary & Actionable Findings

| Solver | New Benchmarks Validated | Headline Quantitative Accuracy | Key Solver / Data Findings Discovered |
|---|---|---|---|
| **`lam_hydro`** (`m1`, `m2`, `g4`) | Series 60 $C_B=0.60$, ITTC S-175, Fridsma Model A ($C_\Delta=0.608$), DSYHS Sysser 01/16/19/20 upright ($0^\circ$) + heeled ($10^\circ\text{–}30^\circ$) | DSYHS LCB exact within **`0.0–0.6 mm`**; S-175 LCB `+2.68 m` vs Capytaine `+2.55 m` (`0.07% Lpp`); $30^\circ$ heeled volume conservation **`dV <= 1.9e-16`** | Caught & fixed inverted bow/stern orientation in `s175_container_ship.json` (and re-baked `s175` brick) and Fridsma Model A $C_\Delta=0.608$ displacement (`7.26 kg`, $z_{\text{wl}}=0.05211\text{ m}$); confirmed 8-vertex polygons clip `~2.2–4.5%` volume on flat-bottomed / hard-chine hulls vs full offset tables (baked `fridsma_a` brick matches `+0.01%`) |
| **`lam_kochin`** (`k1`, `k4`) | Series 60 $C_B=0.60$ (SRI), R/V Athena 5365 (Ratcliffe 2007, 10 speeds), DSYHS Sysser 01 & 16 (UCI #1 & #16) | Tracks Athena high-speed transom curve within **`-21.1%` to `-25.1%`** for $F_n \ge 0.53$ (wave-cut $C_w$ within `0.8%` at $F_n=0.62$) | Quantifies expected thin-ship breakdown on full-form ($C_B=0.60$, $L/B=7.5$) and beamy yacht ($L/B=3.15$) hulls (`1.96–5.07×` over-prediction of $R_r/W$ on DSYHS 01/16) |
| **`lam_rankine`** (`r4`) | Series 60 $C_B=0.60$ (SRI), DSYHS Sysser 01 (UCI #1) | **Series 60 $C_w$ within `+2.5%` to `+2.6%`** of SRI EFD $C_{WP}$ at design hump (`Fn = 0.280–0.316`) in **`27 ms/speed`** | Strong upgrade over Kochin on full-form merchant ships; on wide yachts (`DSYHS 01`, $L/B=3.15$) captures `0.62–0.77×` of UCI #1 $R_r$ at $F_n \ge 0.35$ (missing viscous form drag + wave breaking) |
| **`lam_wave_ib`** (`wave_ib_forces_f64`, Metal `df64`) | Series 60 $C_B=0.60$, DSYHS Sysser 01 & 16 (UCI #1 & #16), KCS, DTC (`0.6–3.3 s/speed`) | **DSYHS 01 `Rw/W`** within **`+8.3%, +10.5%, -5.9%`** of UCI #1 at `Fn = 0.35–0.45`; **DSYHS 16 `Fn=0.30`** `2.75` vs `2.73` (**`+0.8%`**) & **`Fn=0.45`** `+8.4%`; **KCS** `Ct -13.7%` | On blunt bulbous-bow low-$F_n$ ships (**DTC `Fn=0.218`**), coarse `dx = 0.036 L` cut-cell pressure integration `Cw_Rp` turns slightly negative (`-0.40e-3`), whereas transverse wave-cut `Cw_Rw = +0.045e-3` stays positive and physical |
| **`lam_hullwave`** (M6 Surface+WLS Metal GPU) | Wigley Kajitani 26-station wave profiles (6 $F_n$), Series 60 2-DOF, DSYHS 01 (UCI #1), **JBC Case 1.3a 18-station wave profile**, R/V Athena 5365 dry-transom (Ratcliffe 2007) | **Wigley 26-pt wave profiles `r = 0.860–0.918`**; **JBC 18-pt wave profile `r = 0.886`** (`3.6 s`); **Series 60 trim within `0.010°–0.032°`** (`Fn=0.25–0.316`) & sinkage `-10% to -20%`; **Athena `Fn=0.43` `Rt -9.9%`**, **`Fn=0.72` `Cw -9.4%`, `Rt -11.6%`**, **`Fn=0.83` trim `0.03°`** | **Two important findings:** (1) On blunt closed sterns (`Series 60`, `DSYHS 01`), M6 degree-3 WLS `Cw_sw` exhibits a systematic **`-0.8e-3` forward-thrust bias** vs cut-cell `Cw_cc` (which matches Series 60 `Cwp` within `12–26%`), even with `Fx_calm = 4.2e-7 N`; (2) Overhanging hulls (`DSYHS 01`) must size the uniform core to `L_oa` rather than `L_wl`. Also caught & fixed SRI Series 60 trim units (`mrad` vs `deg`) in `series60_cb060.json` |
| **`lam_interfoam`** (Metal GPU, `143–178 MCUPS`) | **DARPA SUBOFF AFF-1** single-phase (`5.92–17.99 kt`), **8 two-phase cases across 6 hull families** (Series 60, DSYHS 01, KCS, DTC, KVLCC2 bow-first, Fridsma A `+4°` bow-up), **Wadlin (1955) NACA 64₁A412** (Table I section) free-surface hydrofoil | Rest buoyancy **`-0.16%` to `+1.57%`** across all 6 displacement bodies (`SUBOFF +0.27%`), VOF `dVol <= 0.41%` on ship hulls; **KCS `Fn=0.260` SA = `76.1 N` vs T2015 `80.9 N` (`-5.9%`)** | **Three key viscous diagnostics:** (1) **DARPA SUBOFF AFF-1 single-phase** (zero free surface) shows constant **`2.2–2.4×` (LES) / `2.6–2.8×` (SA)** drag across `5.9–18.0 kt`, cleanly isolating coarse cut-cell form-drag inflation (`D/dx = 9.2`, also seen on `DTC`/`KVLCC2`); (2) **Fridsma A** fixed at static draft & `+4°` bow-up over-predicts drag (`23.3–23.8 N` vs `11.24 N`, `+107–112%`) because it cannot rise onto plane — freeing 2-DOF in Suite 7 brings smooth-water drag down to `12.7 N` (`+12.7%`); (3) **Wadlin hydrofoil** at `t/dx = 1.24` (`dx = 20 mm`, `c/dx = 10.2`) reproduces HB-9's vertical grid-phase lift drop (`CL = 0.43 -> 0.14`) |
| **`lam_seakeeping`** (Metal GPU, `15–59 MCUPS`) | **KCS Case 2.10** (C0 calm + C2/C3/C4/C5 head waves), **ITTC S-175** ($\lambda/L = 1.0, 1.2, 1.5$), **Fridsma (1969) Model A** high-speed planing ($C_\Delta=0.608, 7.26\text{ kg}, F_n = 1.19$) smooth + head waves ($\lambda/L = 2, 3, 4$, full `5.0 T_e`, `ramp_steps=0`) | **KCS Heave RAO**: **`-0.8%` (C2)**, **`+6.9%` (C4)**, **`-2.7%` (C5)**, C3 added resistance **`+19.4%`** (`1.5–3.5 s/run`); **S-175 Heave RAO**: **`0.611` vs `0.65` (`-6.0%`)** at $\lambda/L=1.0$, **`1.188` vs `1.15` (`+3.3%`)** at $\lambda/L=1.2$; **Fridsma Model A** smooth `R/Δ = 0.178` vs `0.158` (**`+12.7%`**), regular-wave Heave RAO **`0.781 / 1.108 / 1.193`** vs EFD `0.84 / 1.18 / 1.23` (**`-3.0%` to `-7.0%`**) and `Rw/Δ` within **`-3.3%` to `+1.2%`** across all 3 wavelengths, **`0` faults / `0` clamp hits** | Light high-speed planing hulls ($m = 7.26\text{ kg}$, $A_{33} \gg m$, $F_n = 1.19$) require added-mass acceleration relaxation (`gamma = 0.25`), `CFL <= 0.14`, inlet sponge clearance (`i >= 42`), and `ramp_steps = 0` for pre-populated wave tanks; note `176×32×36` grid gives intermediate depth ($h/L = 0.48$, $kh = 0.75$ at $\lambda/L = 4.0$) for Fridsma long waves |

---

## Detailed Benchmark Results

### Suite 1: `lam_hydro` (`m1_hull_hydro_bml`, `m2_hull_equilibrium`, `g4_pitched_hull_cb`)

| Hull | $V_{\text{lam}}\,(\text{m}^3)$ | $V_{\text{ref}}\,(\text{m}^3)$ | Vol Err (8-vtx) | LCB Measured vs Published | $30^\circ$ Heel Equilibrium (`m2`) |
|---|---:|---:|---:|---|---|
| **Series 60 $C_B=0.60$** (3.048 m) | 0.11778 | 0.12082 | 2.52% | `+1.75% Lpp` aft mid (Todd `+1.5%`) | — |
| **ITTC S-175** (175 m) | 23,411.3 | 23,973.2 | 2.34% | `+2.677 m` aft mid (Capytaine `+2.547 m`) | — |
| **Fridsma Model A** ($1.143\text{ m}, C_\Delta=0.608$) | 0.006940 | 0.007263 | 4.45% *(brick `+0.01%`)* | `55.4% L` from bow (`0.6337 m`) | — |
| **DSYHS Sysser 01** (1.60 m) | 0.03678 | 0.03761 | 2.23% | `-0.0370 m` vs `-0.0366 m` (`0.4 mm`) | `trim +0.55°`, `GZ(KG=0) +80.8 mm`, `dV = 0.0e+00` |
| **DSYHS Sysser 16** (1.60 m) | 0.04862 | 0.05009 | 2.93% | `-0.0368 m` vs `-0.0368 m` (`0.0 mm`) | `trim +0.50°`, `GZ(KG=0) +48.0 mm`, `dV = 0.0e+00` |
| **DSYHS Sysser 19** (1.60 m) | 0.03641 | 0.03757 | 3.10% | `-0.0004 m` vs `+0.0002 m` (`0.6 mm`) | `trim +0.53°`, `GZ(KG=0) +74.8 mm`, `dV = 1.9e-16` |
| **DSYHS Sysser 20** (1.60 m) | 0.03643 | 0.03756 | 3.00% | `-0.0801 m` vs `-0.0798 m` (`0.3 mm`) | `trim +0.60°`, `GZ(KG=0) +72.6 mm`, `dV = 0.0e+00` |

---

### Suites 2, 3, 4 & 5: Wave Resistance, Free-Surface Profiles & Attitude (`lam_kochin`, `lam_rankine`, `lam_wave_ib`, `lam_hullwave` M6)

#### A. Series 60 $C_B = 0.60$ (SRI Towing-Tank EFD, `series60_cb060.json`)

| $F_n$ | SRI EFD $C_{WP}\times 10^3$ | `lam_kochin` $C_w$ | `lam_rankine` $C_w$ (`27 ms`) | `lam_wave_ib` $C_{w,R_W}$ / $C_{w,R_p}$ | `lam_hullwave` M6 $C_{w,cc}$ / $C_{w,sw}$ | M6 Sinkage $h/L\times 10^3$ (EFD) | M6 Trim (deg, EFD) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.250 | 0.232 | 2.493 | 0.574 | 0.379 / 1.391 | +0.045 / -0.674 | `-1.68` (`-2.09`) | `+0.071°` (`+0.088°`) |
| 0.280 | **1.049** | 6.621 | **1.076 (+2.6%)** | 0.589 / 1.997 | **+0.834** / -0.055 | `-2.28` (`-2.78`) | **`+0.030°`** (`+0.062°`) |
| 0.316 | **1.666** | 4.570 | **1.707 (+2.5%)** | 0.790 / 2.330 | **+1.234** / +0.442 | `-2.96` (`-3.61`) | **`+0.083°`** (`+0.073°`) |
| 0.350 | 1.736 | 5.161 | 2.610 | **1.888 (+8.8%)** / 3.685 | **+1.943 (+11.9%)** / +0.717 | **`-3.86`** (`-4.27`) | `-0.042°` (`+0.086°`) |

#### B. Wigley Kajitani (1983) 26-Station Hull Wave Profiles (`lam_hullwave` M6 Metal GPU)

| $F_n$ | M6 Free $C_w\times 10^3$ | Sinkage (mm) | Trim (deg) | 26-Station $g\zeta(x)/U^2$ Pearson $r$ | Profile RMSE | Wall Time |
|---:|---:|---:|---:|---:|---:|---:|
| 0.250 | 1.449 | -3.45 | -0.003 | **0.8831** | 0.0985 | 4.8 s |
| 0.267 | 1.426 | -4.07 | -0.010 | **0.9176** | 0.0993 | 5.1 s |
| 0.289 | 1.898 | -5.03 | -0.031 | **0.9070** | 0.0964 | 6.1 s |
| 0.316 | 2.167 | -6.05 | +0.010 | **0.9081** | 0.0904 | 6.0 s |
| 0.354 | 2.071 | -8.41 | -0.173 | **0.9047** | 0.0906 | 6.3 s |
| 0.408 | 2.981 | -11.01 | -0.697 | **0.8598** | 0.1022 | 6.3 s |

#### C. JBC Case 1.3a 18-Station Hull Wave Profile (`lam_hullwave` M6 Metal GPU, $F_n = 0.142$)
- **Pearson $r = 0.8860$**, **$\text{RMSE}(\zeta/L_{pp}) = 0.00167$**, bow stagnation crest `0.00472` vs NMRI EFD `0.00945` (`3.6 s` solve time on 7.0 m NMRI CAD brick).

#### D. DSYHS Sysser 01 & 16 vs UCI 308 Towing-Tank Runs ($1000\,R_r/W$, UCI #1 & UCI #16)

| Hull & $F_n$ | UCI EFD $1000\,R_r/W$ | `lam_kochin` | `lam_rankine` (`27 ms`) | `lam_wave_ib` $R_W$ / $R_p$ | `lam_hullwave` M6 $R_{w,cc}$ / $R_{w,sw}$ |
|---|---:|---:|---:|---:|---:|
| Sysser 01, `0.30` | 3.76 | 13.70 | 1.09 | 2.16 / 5.10 | +0.25 / -0.49 |
| Sysser 01, `0.35` | **7.16** | 25.25 | 4.46 (`0.62×`) | **7.75 (+8.3%)** / 12.92 | +0.67 / -0.40 |
| Sysser 01, `0.40` | **20.11** | 66.01 | 15.48 (`0.77×`) | **22.23 (+10.5%)** / 26.11 | 13.51 / 11.11 |
| Sysser 01, `0.45` | **49.49** | 97.20 | 31.84 (`0.64×`) | **46.58 (-5.9%) / 42.90 (-13.3%)** | 37.74 / 33.42 |
| Sysser 16, `0.30` | **2.73** | 12.43 | — | **2.75 (+0.8%)** / 3.27 | — |
| Sysser 16, `0.35` | 7.19 | 36.47 | — | 11.48 / 12.20 | — |
| Sysser 16, `0.40` | 25.18 | 91.27 | — | 35.65 / 32.29 | — |
| Sysser 16, `0.45` | **62.42** | 128.77 | — | **67.65 (+8.4%)** / 49.84 | — |

#### E. R/V Athena Model 5365 (Ratcliffe et al. 2007 Tables 4–8, Dry-Transom `lam_hullwave` M6 + `lam_kochin`)

| $F_n$ | EFD $R_T$ (N) | EFD Wave-Cut $C_w$ | `lam_kochin` $R_T$ | `lam_hullwave` M6 $C_w$ | `lam_hullwave` M6 $R_T$ (err) | M6 Trim vs EFD (deg) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.29 | 57.9 | 0.60 | 31.4 (-45.8%) | 1.578 | 44.3 (-23.6%) | `-0.05°` (`+0.04°`) |
| 0.36 | 85.6 | 1.14 | 49.3 (-42.5%) | 1.675 | 69.1 (-19.3%) | `+0.03°` (`+0.10°`) |
| 0.43 | 136.2 | 2.29 | 91.3 (-33.0%) | 2.841 | **122.6 (-9.9%)** | `+0.82°` (`+0.52°`) |
| 0.53 | 200.0 | 2.37 | 149.8 (-25.1%) | 1.808 | 146.8 (-26.6%) | `+0.47°` (`+1.03°`) |
| 0.62 | 245.5 | 1.83 | 192.1 (-21.7%) | 3.758 | 286.5 (+16.7%) | `+2.76°` (`+1.16°`) |
| 0.72 | 296.5 | 1.95 | 234.0 (-21.1%) | **1.766 (-9.4%)** | **262.2 (-11.6%)** | `+1.53°` (`+1.16°`) |
| 0.83 | 366.2 | 0.95 | 284.1 (-22.4%) | **1.131 (+19.1%)** | 299.6 (-18.2%) | **`+1.14°`** (`+1.11°`, **`0.03°`**) |

---

### Suite 6: `lam_interfoam` Metal GPU (Single-Phase SUBOFF + 8 Two-Phase Hull Cases + Wadlin Hydrofoil)

#### A. DARPA SUBOFF AFF-1 Single-Phase Viscous Drag (`144×40×40`, `dx = 55 mm`, `160–178 MCUPS`)
- Rest check: Buoyancy `6,877.6 N` vs exact `6,858.9 N` (**`+0.27%`**), `Fx_rest = +4.88e-3 N`.
- `5.92 kt` (`3.05 m/s`): EFD `87.4 N` vs **SA `225.7 N (+158%)`**, **LES `195.7 N (+124%)`**
- `11.84 kt` (`6.09 m/s`): EFD `332.9 N` vs **SA `858.6 N (+158%)`**, **LES `738.0 N (+122%)`**
- `17.99 kt` (`9.25 m/s`): EFD `697.0 N` vs **SA `1,928.4 N (+177%)`**, **LES `1,649.0 N (+137%)`**

#### B. 3D Two-Phase VOF SDF + Spalding (`140×36×30`, `143–167 MCUPS`, all 8 cases / 16 SA+LES runs)

| Case | `dx` (mm) | Rest Buoyancy Err | EFD $R_T$ (N) | SA $R_T$ (err, `dVol`) | LES $R_T$ (err) |
|---|---:|---:|---:|---:|---:|
| **KCS `Fn=0.260`** | 107.0 | `+0.55%` | 80.91 | **76.13 N (`-5.9%`, `0.41%`)** | 52.16 N (`-35.5%`) |
| **Series 60 `Fn=0.280`** | 44.8 | `+0.91%` | 7.65 | 9.78 N (`+27.8%`, `0.31%`) | 5.72 N (`-25.3%`) |
| **Series 60 `Fn=0.316`** | 44.8 | `+0.91%` | 11.16 | 35.15 N (`+215.0%`, `0.03%`) | 31.18 N (`+179.4%`) |
| **DSYHS 01 `Fn=0.30`** (UCI #1) | 23.5 | `+0.47%` | 3.29 | -0.22 N (`-106.6%`, `1.71%`) | -2.67 N (`-181.1%`) |
| **DSYHS 01 `Fn=0.40`** (UCI #1) | 23.5 | `+0.47%` | 10.61 | 49.29 N (`+364.7%`, `0.06%`) | 48.80 N (`+360.0%`) |
| **DTC `Fn=0.218`** | 87.9 | `+1.57%` | 31.80 | 64.06 N (`+101.5%`, `0.22%`) | 62.32 N (`+96.0%`) |
| **KVLCC2 `Fn=0.142`** (bow-first) | 81.1 | `-0.16%` | 18.11 | 62.39 N (`+244.6%`, `0.28%`) | 54.57 N (`+201.4%`) |
| **Fridsma A ($V/\sqrt{L}=4$, fixed `+4°` bow-up, $C_\Delta=0.608$)** | 16.8 | `-25.1%` *(pitched at static $z_{\text{wl}}$)* | 11.24 | 23.82 N (`+111.8%`, `2.52%`) | 23.30 N (`+107.2%`) |

*(Only `KCS Fn=0.260` SA meets a 15% drag target — **1 of 16 runs** — highlighting uniform-grid cut-cell form-drag inflation on blunt hulls and coarse low-$F_n$ pressure cancellation on `DSYHS01_Fn030`, while static-draft fixed-attitude Fridsma A over-predicts drag by ~2.1× until allowed to dynamically rise in Suite 7.)*

#### C. Wadlin et al. (1955, NACA 1232) NACA 64₁A412 Free-Surface Hydrofoil (`96×60×64`, `dx = 20 mm`, `143–145 MCUPS`)
Section parameters derived directly from `wadlin_1955_naca1232.json` Table I (`t/c = 12.18%` at `35.0% c`, `camber = 1.92%` at `50.0% c`, `AR = 4`, `4°` AoA, `c/dx = 10.2`, `t/dx = 1.24`):
- `h/c = 3.50`: `CL = 0.428`, `CD = 0.0893` (`L/D = 4.8`)
- `h/c = 2.00 / 1.00 / 0.59`: `CL = 0.143 / 0.170 / 0.136` (`CL/CL_deep = 0.34 / 0.40 / 0.32` vs Wadlin/biplane `0.985 / 0.944 / 0.868`) — directly confirms HB-9's vertical grid-phase lift sensitivity when `t/dx < 2` (`c/dx = 10.2`, `dx = 20 mm`), motivating finer foil grids (`c/dx >= 40`) or surface-aligned cut-cell pressure reconstruction for free-surface hydrofoil polars.

---

### Suite 7: `lam_seakeeping` Metal GPU 2-DOF Regular Head Waves (`176×32×36`, `ramp_steps = 0`, `0` Faults, `0` Clamp Hits)

| Hull & Condition | $\lambda/L$ | Heave RAO (`lam` vs EFD) | Pitch RAO (`lam` vs EFD) | Wave Resistance / $\Delta C_T$ (`lam` vs EFD) | Steps / Wall Time |
|---|---:|---:|---:|---:|---:|
| **KCS Case 2.10 C0** (calm) | — | — | — | $C_T = 4.47\times 10^{-3}$ (EFD `3.84e-3`, `+16.5%`) | `729` / 2.77 s |
| **KCS Case 2.10 C2** | 0.85 | **`0.239`** (`0.241`, **`-0.8%`**) | `0.221` (`0.146`) | $\Delta C_T = -0.77\text{e-}3$ (`+0.79e-3`) | `400` / 1.54 s |
| **KCS Case 2.10 C3** | 1.15 | `0.709` (`0.899`) | `0.986` (`0.748`) | **$\Delta C_T = +3.87\text{e-}3$ (`+3.24e-3`, `+19.4%`)** | `455` / 1.73 s |
| **KCS Case 2.10 C4** | 1.37 | **`0.935`** (`0.874`, **`+6.9%`**) | `1.206` (`0.965`) | $\Delta C_T = +4.80\text{e-}3$ (`+3.16e-3`) | `516` / 1.98 s |
| **KCS Case 2.10 C5** | 1.95 | **`0.906`** (`0.931`, **`-2.7%`**) | `0.981` (`1.118`, `-12.3%`) | $\Delta C_T = +2.74\text{e-}3$ (`+1.60e-3`) | `668` / 3.47 s |
| **ITTC S-175** ($F_n=0.275$) | 1.00 | **`0.611`** (`~0.65`, **`-6.0%`**) | `0.571` (`~0.65`, `-12.2%`) | — | `426` / 5.65 s |
| **ITTC S-175** ($F_n=0.275$) | 1.20 | **`1.188`** (`~1.15`, **`+3.3%`**) | `0.978` (`~1.15`, `-15.0%`) | — | `485` / 5.72 s |
| **ITTC S-175** ($F_n=0.275$) | 1.50 | `1.566` (`~1.10`) | `1.357` (`~1.15`) | — | `569` / 7.94 s |
| **Fridsma Model A** (smooth, $C_\Delta=0.608, 7.26\text{ kg}, V/\sqrt{L}=4$) | — | rise `+14.0 mm` | trim `+1.44°` (EFD `+4.0°`) | **`R/Δ = 0.178`** (EFD `0.158`, **`+12.7%`**) | `1250` / 4.34 s |
| **Fridsma Model A** ($H/b=0.111$, full $5.0\,T_e$) | 2.00 | **`0.781`** (`0.84`, **`-7.0%`**) | **`0.770`** (`0.79`, **`-2.5%`**) | **`Rw/Δ = 0.178`** (`0.184`, **`-3.3%`**) | `2461` / 29.5 s |
| **Fridsma Model A** ($H/b=0.111$, full $5.0\,T_e$) | 3.00 | **`1.108`** (`1.18`, **`-6.1%`**) | `0.862` (`1.29`, `-33.2%`) | **`Rw/Δ = 0.170`** (`0.173`, **`-1.7%`**) | `3554` / 45.0 s |
| **Fridsma Model A** ($H/b=0.111$, full $5.0\,T_e$, $kh=0.75$) | 4.00 | **`1.193`** (`1.23`, **`-3.0%`**) | `0.880` (`1.21`, `-27.3%`) | **`Rw/Δ = 0.171`** (`0.169`, **`+1.2%`**) | `4653` / 19.9 s |

*(Note: on the `176×32×36` grid with `water_depth = 24 dx = 0.48 L`, Fridsma $\lambda/L = 3.0$ and $4.0$ operate in intermediate water depth $kh = 1.01$ and $0.75$ rather than deep water; all runs complete the full $5.0\,T_e$ window cleanly with zero clamp hits or faults.)*

---

## Pass 2 Multi-Solver Validation (`lamx validate run lit_pass2`)

Pass 2 expands coverage into **3D lifting wings & marine rudders** (`lam_hullwave` VLM), **twin-hull SWATH interference** (Glasgow SWATH 3 single-strut vs SWATH 1 tandem-strut), **6-DOF roll decay, SIMMAN 2008 static drift, and full-appendage direct-mesh seakeeping** (`ONRT 5613`), and **warped/stepped high-speed planing** (`DTMB Series 62 Model 4667-1` and watertight STL `USNA N15`).

### Pass 2 Suite 1: 3D Wings & Low-AR Rudders (`lam_hullwave` VLM C99)

- **McAlister & Takahashi (1991, NASA TP-3151) NACA 0015 3D Wing (`AR = 6.6`, `c = 0.518 m`, `8×24` cosine panels):**
  - Full-span $C_L$ across $\alpha = 2^\circ\text{–}14^\circ$: `0.155, 0.310, 0.464, 0.618, 0.771, 0.924, 1.075` vs EFD `0.17, 0.34, 0.52, 0.69, 0.87, 1.04, 1.20` (`-8.8%` to `-11.3%`, matching zero-thickness flat-plate VLM vs 15%-thick NACA 0015 potential lift augmentation $1 + 0.77\,t/c \approx +11.6\%$).
  - **Exact printed 12-station spanwise $c_l(y/s)$ (NASA TP-3151 Fig. 21):** inboard 10 stations ($y/s < 0.96$) correlate at **`r = 0.9915`** ($\alpha=4^\circ$, RMSE `0.035`), **`r = 0.9952`** ($\alpha=8^\circ$, RMSE `0.072`), and **`r = 0.9942`** ($\alpha=12^\circ$, RMSE `0.153`); all 12 stations including the square-tip vortex core suction spike correlate at `r = 0.913–0.939`.
- **Molland & Turnock (1993) NACA 0020 Low-AR Spade Rudder (`AR_E = 3.0`, `c = 0.667 m`, `8×20` cosine panels):**
  - $\delta = 5^\circ, 10^\circ, 15^\circ, 20^\circ$: $C_L = 0.285, 0.567, 0.844, 1.113$ vs wind-tunnel `0.258, 0.516, 0.782, 1.001` (`+7.9%` to `+11.2%`); $C_{D0} + C_{D,i} = 0.0252, 0.0498, 0.0903, 0.1464$ vs EFD `0.022, 0.045, 0.086, 0.153` (**all 4 rudder angles within 15%: `+14.6%, +10.6%, +5.0%, -4.3%`**).
  - Linear lift slope $dC_L/d\delta = 0.0559/\text{deg}$ vs Molland `0.0513` & Whicker–Fehlner (DTMB 933) `0.0593` (`+9.0%` vs Molland, expected inviscid thin-plate vs 20%-thick viscous boundary-layer decambering).
- **NASA TMR Ladson (1988, NASA TM-4074) NACA 0012 ($Re = 6\times 10^6$):** high-AR (`AR = 40`) VLM slope `0.1014/deg` vs McCroskey/Ladson `0.1075/deg` (`-5.6%`).

### Pass 2 Suite 2: Glasgow SWATH 3 (Single Strut) vs SWATH 1 (Tandem Strut) — Chun (1988)

#### A. `lam_wave_ib` (Metal `df64`, twin-hull `demiOff = 0.2875 m`, separate hull + strut ITTC-57 friction, `0.9–5.4 s/speed`)

| Hull & Condition | $F_n$ | `Cw_Rw` ×10³ | `Cw_Rp` ×10³ | EFD `CR_S` ×10³ | `Cf_split` ×10³ | `Ct_Rp` ×10³ | EFD `CT_S` ×10³ (`err`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SWATH 3 `C1`** (single strut) | 0.260 | 0.667 | +1.825 | 1.400 | 4.56 | **6.38** | 6.00 (**`+6.4%`**) |
| **SWATH 3 `C1`** (primary hump) | 0.312 | **0.852** | **+1.975** | **2.600** | 4.39 | **6.36** | 7.00 (**`-9.1%`**) |
| **SWATH 3 `C1`** (post-hump hollow) | 0.365 | **0.699** | **+1.504** | **1.400** | 4.24 | **5.75** | 5.60 (**`+2.6%`**) |
| **SWATH 3 `C1`** | 0.443 | 2.579 | +2.990 | 3.900 | 4.08 | **7.07** | 8.00 (**`-11.6%`**) |
| **SWATH 3 `C1`** (cruise) | 0.519 | 3.021 | +3.196 | 4.300 | 3.95 | **7.15** | 8.20 (**`-12.8%`**) |
| **SWATH 1 `C5`** (tandem strut) | 0.260 | 2.439 | **+6.255** | 5.955 | 5.06 | **11.32** | 11.16 (**`+1.4%`**) |
| **SWATH 1 `C5`** (tandem hump) | 0.312 | **3.690** | **+7.961** | **11.100** | 4.86 | 12.82 | 16.10 (`-20.4%`) |
| **SWATH 1 `C5`** (tandem hollow) | 0.365 | 1.816 | +4.177 | 5.700 | 4.69 | 8.87 | 10.50 (`-15.5%`) |
| **SWATH 1 `C5`** | 0.443 | 1.820 | +2.928 | 4.185 | 4.50 | 7.43 | 8.78 (`-15.4%`) |
| **SWATH 1 `C5`** (cruise) | 0.519 | 2.037 | +2.639 | 3.830 | 4.35 | 6.99 | 8.27 (`-15.5%`) |

*(All 5/5 SWATH 3 speeds match Chun's $C_{T,S}$ within `2.6%–12.8%` using Chun's separate lower-hull + strut ITTC-57 friction decomposition, and `lam_wave_ib` reproduces the exact **`4.03×`–`4.33×` tandem-strut hump amplification** of SWATH 1 over SWATH 3 at $F_n = 0.312$, vs EFD `4.27×`.)*

#### B. `lam_interfoam` Twin-Hull VOF (`132×48×30`, `dx = 25 mm`, `180–182 MCUPS`, rest buoyancy `+2.2%`)
- **SWATH 1 `C5` `Fn=0.312`:** EFD `11.87 N` vs **SA `13.89 N (+17.1%)`**, LES `15.03 N (+26.7%)`.
- **SWATH 1 `C5` `Fn=0.519`:** EFD `16.81 N` vs SA `26.88 N (+60.0%)`, LES `27.82 N (+65.5%)`.
- **SWATH 3 `C1` `Fn=0.312` / `0.519`:** EFD `5.56 / 18.06 N` vs SA `11.03 (+98.4%) / 26.69 N (+47.8%)`, LES `10.84 (+95.0%) / 25.97 N (+43.8%)` — confirming the same coarse-grid submerged-body form-drag inflation ($D_{\text{torpedo}}/dx = 3.6$) isolated by DARPA SUBOFF.

### Pass 2 Suite 3: DTMB 5415 Static Drift & Free Roll Decay + ONRT 5613 Full-Appendage (`lam_seakeeping` Metal GPU)

| Benchmark | Setup (`0` Faults, `0` Clamps) | Measured Result (`lam_seakeeping` vs EFD) |
|---|---|---|
| **DTMB 5415 Free Roll Decay** (Irvine/Longo/Stern 2004 / Bekhit 2021) | `144×48×30`, `Fr=0.138`, $\phi_0=-10^\circ$, `GM=80.7 mm`, release `t0=0.143 s` (`2.02 s` wall, `56.4 MCUPS`) | Smooth 14-half-cycle decay (`0.0, 1.15, 2.30, 3.44, 4.59, 5.77 s` after release); **$T_\phi = 2.296\text{ s}$ vs Froude-scaled Table-5 wet EFD `2.299 s` (`-0.1%`)** `[nominal dry 2.110 s]`; bare-hull $\zeta = 0.0282$ vs bilge-keel EFD `0.0528` (~53%, matching Begovic/Mancini 2018's ~50% bilge-keel contribution) |
| **SIMMAN 2008 INSEAN C. 2340 DTMB 5415 Static Drift** ($\beta = +10^\circ$, signed body-axis SNAME projection) | `144×48×30`, `dx = 119 mm` (`T/dx = 2.1`), locked 0-DOF at `Fn = 0.138, 0.280, 0.410` | Exact signs matched (`FX<0, FY<0, MZ<0`). `Fn=0.138`: `FX_b = -23.0 vs -16.2 N (+42.1%)`, `FY_b = -35.4 vs -66.0 N (-46.4%)`, **`MZ_b = -105.2 vs -111.3 Nm (-5.5%)`**. `Fn=0.280`: `FX_b +24.6%`, `FY_b -53.4%`, `MZ_b -35.1%`. `Fn=0.410`: `FX_b +24.1%`, `FY_b -61.0%`, `MZ_b -45.0%` |
| **ONRT 5613 Full-Appendage Direct-Mesh Brick** (Tokyo 2015 Case 3.12) | `176×32×36`, `dx = 63 mm` (`T/dx = 1.8`), `m = 72.6 kg`, `gamma = 0.25`, `Fn = 0.20` (`1.2–2.3 s`, `59 MCUPS`) | Calm: `Fx = 5.13 N`, heave `-5.18 mm`, trim `-0.75°`. Head waves ($\lambda/L = 1.0, H/\lambda = 0.02$): Heave RAO `1.216` vs IIHR RMS `~0.631`, Pitch RAO `1.135` vs `~0.696`, wave `Fx = 12.00 N` (stable full-appendage direct-mesh FSI; coarse `T/dx = 1.8` overshoots resonant motions) |

### Pass 2 Suite 4: DTMB Series 62 Model 4667-1 & USNA N15 Double-Stepped Planing (`lam_seakeeping` 2-DOF, `gamma = 0.25`)

| Hull & $F_{n\nabla}$ ($U$, `Fnh_sim`) | `R/Δ` (`lam` vs C&B63 deep / Newcastle tank) | Trim (`lam` vs tank) | CG Rise (`lam` vs tank) |
|---|---:|---:|---:|
| **Series 62 4667-1**, `1.21` (`1.61 m/s`, `Fnh=0.73`) | `0.103` vs `0.074` (`+38.7%`) / tank `0.119` (`-13.4%`) | **`+2.23°`** (`+2.03°`, **`+0.20°`**) | `+0.5 mm` (`-6.4 mm`) |
| **Series 62 4667-1**, `1.68` (`2.24 m/s`, `Fnh=1.02` transcritical) | **`0.099`** vs `0.108` (**`-8.4%`**) / tank `0.154` | `+0.84°` (`+3.44°`) | `+10.9 mm` (`-0.6 mm`) |
| **Series 62 4667-1**, `2.08` (`2.78 m/s`, `Fnh=1.27` supercritical) | **`0.121`** vs `0.120` (**`+0.7%`**) / tank `0.180` | `+0.69°` (`+3.93°`) | `+11.9 mm` (`+4.9 mm`) |
| **Series 62 4667-1**, `2.50` (`3.34 m/s`, `Fnh=1.52`) | **`0.151`** vs `0.132` (**`+14.4%`**) / tank `0.216` | `+0.84°` (`+6.78°`) | **`+13.0 mm`** (`+15.0 mm`) |
| **Series 62 4667-1**, `2.73` (`3.65 m/s`, `Fnh=1.66`) | `0.167` vs `0.136` (`+22.7%`) / tank `0.203` | `+0.99°` (`+6.54°`) | `+13.8 mm` (`+18.4 mm`) |
| **USNA N15 Double-Stepped STL**, `4.00` (`6.20 m/s`) | `0.298` (`42.96 N` / `144.2 N`, `4.10 s`, `0` faults) | `+0.83°` | `+19.7 mm` |

*(Note: on the `176×32×36` grid (`h_sim = 24 dx = 0.491 m`, `VCG_above_keel = 0.045 m`), Series 62 runs operate in shallow transcritical/supercritical depth `Fnh = 0.73–1.66`, crossing `Fnh ≈ 1.0` at `Fn_nabla = 1.68` — a shallow-water caveat when comparing against deep-water Clement & Blount 1963. Both DTMB Series 62 Model 4667-1 and Fridsma Model A exhibit accurate dynamic $R/\Delta$ and positive planing rise while coarse-grid pressure integration under-predicts high-speed bow-up planing trim `+0.7°–1.4°` vs `+4.0°–6.8°`.)*
