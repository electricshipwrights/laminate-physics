# Laminate Physics — 3D Hydrodynamics & CFD Simulations Corpus

A corpus of nine progressive 3D marine hydrodynamics, boundary-element, reverse-mode AD shape-optimization, Lattice–Boltzmann URANS & Large-Eddy Simulation (LES), two-phase Volume-of-Fluid (`interFoam`), and coupled 6-DOF vessel-in-waves seakeeping simulations written in **[Laminate (`electricshipwrights/laminate`)](https://github.com/electricshipwrights/laminate)** — a 35-primitive point-free concatenative array language that compiles to vectorized C99 and Apple Metal GPU compute shaders.

- **Plain-English Guide, Speed & Physics-Quality Scorecard:** **[`docs/CFD.md`](docs/CFD.md)**
- **Interactive GPU Showcase (WebGL 3D MARIN Dam-Break + Wake/VOF/URANS Visualizations):** **[`docs/index.html`](docs/index.html)** *(rebuilt via `python3 scripts/build_gh_pages.py`)*
- **Language & Compiler Toolchain (`lam`):** **[`electricshipwrights/laminate`](https://github.com/electricshipwrights/laminate)**

---

## Shared Physics Standard Library ([`stdlib/`](stdlib/))

All physics corpora share a modular `.lam` standard library imported natively via `import "../stdlib/<module>.lam" ;` (with diamond deduplication and compile-time dead-word tree-shaking in `lam`):

| Module | Scope & Shared Primitives |
|---|---|
| [`stdlib/core.lam`](stdlib/core.lam) | Mnemonic zero-SSA routing sigils (`~^`, `^2`, `.\.`, `\~`, `~\~`, `..`, `,,`), higher-order tuple combinators (`pair_*`, `tuple3_*`, `quad_*`), branchless `clamp`/`lerp`/`smooth5`/`harm_mean`, and Float32 `ln_pos`, `softplus_min`, `atan2_f32` |
| [`stdlib/vec.lam`](stdlib/vec.lam) | 2D vectors & complex phasors (`cis`, `rot2_cw`, `c_mul`, `c_exp`), 3D vector algebra (`v3_add`/`sub`/`scale`/`dot`/`cross`/`lerp`/`brink`), `3×3` tensors (`m3_transpose`, `m3_norm2`), and `SE(3)` quaternion-to-`SO(3)` `quat_to_rt` |
| [`stdlib/stencil3d.lam`](stdlib/stencil3d.lam) | Zero-copy 3D `shift3d` neighbor-gather combinators (`shift3d_neg`, `pull_nbr_pair`, `pull_nbr6_k`, `pull_nbr6`, `map_nbr6`) |
| [`stdlib/rootfind.lam`](stdlib/rootfind.lam) | Fixed-iteration differentiable 12-step Pegasus bracketed root-finder (`pegasus_loop`) |
| [`stdlib/waves.lam`](stdlib/waves.lam) | Linear/Havelock wave dispersion (`wave_disp`, `hollow_transfer`, `seg_phase`, `havelock_mode`) and 2nd-order directional finite-depth Stokes wave kinematics (`wave_eta_cp`, `wave_ch_pr`, `wave_hyp_vel`) |
| [`stdlib/panels.lam`](stdlib/panels.lam) | 9-point curved-quad Gauss–Legendre quadrature (`quad_gauss9`, `quad_coeffs5`), Froude free-surface reflections, and exact Katz–Plotkin 3D triangle/quad source & doublet potentials (`tri_sd`, `tri_c`, `quad_sd`) |
| [`stdlib/turbulence.lam`](stdlib/turbulence.lam) | Spalart–Allmaras damping & 3D strain invariants (`sa_chi_fv1`, `sa_eddy_visc`, `strain_s2`, `egorov_fs_damp`) plus Vreman (2004) & WALE (1999) algebraic SGS closures (`vreman_ratio`, `vreman_wale_sgs`) |
| [`stdlib/lbm.lam`](stdlib/lbm.lam) | 3D `D3Q19` Hermite macroscopic moments, equilibrium, regularized stress reconstruction, zero-copy 19-velocity streaming, link bounce-back, and sponge relaxation (`d3q19_moments`, `d3q19_eq`, `stream_c19_grid`, `bounce_back`, `lerp_c19`) |
| [`stdlib/vof.lam`](stdlib/vof.lam) | 833:1 air–water mixture EOS (`rho_of`, `mu_of`, `gz_of`), 3D CICSAM / Van Leer TVD face flux (`cicsam_face_flux`), 2-pass Zalesak-MULES FCT limiters (`zalesak_ew_stat`, `zalesak_r_lims`, `zalesak_flux`), and 2nd-order `tvd_lw_face` |
| [`stdlib/physics.lam`](stdlib/physics.lam) | Umbrella module re-exporting all physics stdlib modules (verified across 8 test entrypoints in [`stdlib/tests.lam`](stdlib/tests.lam)) |

---

## Physics Corpora Overview

| Directory | `.lam` Specification | Entrypoints | Physical Model & Highlights |
|---|---|---:|---|
| [`lam_hydro/`](lam_hydro/) | `hydrostatics.lam` (`47` SLOC, `41` words) | `6` | 3D hull cross-section clipping via Green's theorem, nested 12-step `12 iota` Pegasus 2-DOF sinkage + pitch equilibrium, and free-trim $GZ$ stability curves |
| [`lam_kochin/`](lam_kochin/) | `kochin.lam` (`51` SLOC, `46` words) | `5` | 9-point Gauss–Legendre 3D panel quadrature, 1,024-mode Kochin/Havelock wave-resistance spectrum, and 4,096-point 2D Kelvin free-surface ship wake (`1.80 ms` on Apple M1 GPU) |
| [`lam_ad/`](lam_ad/) | `kochin_ad.lam` (`155` SLOC, `152` words) | `3` | Auto-synthesized reverse-mode AD (`lam grad`, `0` manual derivative lines) evaluating all `3,072` 3D mesh vertex wave-drag partials in `10.10 ms` on M1 GPU (`-28.4%` wave drag via L-BFGS) |
| [`lam_froude/`](lam_froude/) | `froude.lam` (`207` lines, `162` words) | `10` | 4-image & 1-image Katz–Plotkin quadrilateral source/doublet panel & trailing-wake influence kernels plus auto-synthesized reverse-AD Jacobians and standalone `.metal` shaders |
| [`lam_urans/`](lam_urans/) | `urans.lam` (`63` SLOC, `58` words) | `5` | 3D `D3Q19` Regularized Lattice–Boltzmann + coupled 3D Spalart–Allmaras eddy-viscosity URANS at $Re = 10^6$ (`221,184` cells = `4.42M` DOFs/step at `0.69 ms`/step) |
| [`lam_les/`](lam_les/) | `les.lam` (`41` local SLOC, `116` words w/ `stdlib`) | `5` | 3D Hybrid Regularized `D3Q19` LBM + scale-normalized Vreman (2004) & WALE (1999) algebraic SGS LES (`245–280 MLUPS`, `59.9–68.4 GB/s`), validated against `256³`-equivalent $Re = 1600$ Taylor–Green Vortex spectral DNS (`16.5×–17.1×` lower same-grid `128³` $E_k$ RMSE than SA-URANS; `4.5×–4.9×` on `64³`) and time-averaged tandem hydrofoil tip-vortex / aft-stabilizer downwash |
| [`lam_vof/`](lam_vof/) | `vof3d.lam` (`36` SLOC, `34` words) | `2` | 3D 2-pass Zalesak-MULES flux-limited Volume-of-Fluid with 3D Iso-Weller & CICSAM interface compression (`0.64`-cell interface sharpness on $128^3 = 2.10\text{M}$ LeVeque swirling-sphere grid) |
| [`lam_interfoam/`](lam_interfoam/) | `interfoam.lam` (`176` SLOC, `168` words) | `8` | 3D 833:1 air–water `interFoam`-class free-surface solver (`p_rgh` balanced-force Pressure-Poisson + 3D CICSAM-MULES + switchable SA-URANS or Vreman 2004 SGS LES + 2nd-order Favre TVD-LW), validated against Stokes wave propagation, Martin & Moyce (1952), and 1,000 Hz SPHERIC Test 2 / MARIN dam-break wave & pressure gauges |
| [`lam_seakeeping/`](lam_seakeeping/) | `seakeeping.lam` (`556` SLOC, `439` words) | `8` | 3D 6-DOF two-phase vessel-in-waves VOF seakeeping solver with analytic `SE(3)` quaternion-rotated 3D Wigley/chine hull SDF smooth cut-cell apertures, interior Brinkman 6-DOF FSI, directional oblique/beam Stokes wave-maker & 4-wall absorbing basin, calm-water free roll decay, and full 6-DOF RAO & wave-drift validation |

---

## Quickstart

### 1. Install the `lam` Compiler CLI

Install `lam` from **[`electricshipwrights/laminate`](https://github.com/electricshipwrights/laminate)** (requires Go 1.23+):

```bash
go install github.com/electricshipwrights/laminate/cmd/lam@latest
```

*(Alternatively, set `LAM_BIN=/path/to/lam` or place a compiled `lam` binary in the root of this repository.)*

### 2. Verify All Nine Physics Corpora

```bash
# Fast VM + DAG + sigil-naming + static Metal GPU tensor-shape verification across all 52 entrypoints
python3 scripts/check_all.py

# Dual-backend verification (VM vs. IEEE-compliant clang -O3 C99)
python3 scripts/check_all.py --backend both

# Triple-backend verification on macOS with an Apple Metal GPU (VM vs. C99 vs. Metal compute shaders)
python3 scripts/check_all.py --backend all
```

### 3. Profile Cost Ledgers & Compile Standalone C99 / Apple Metal Pipelines

```bash
# Inspect static ledger (L_compute + L_plumbing) and hardware-weighted dynamic ops/item (W_dyn)
lam stats -corpus lam_kochin/kochin.lam -problems lam_kochin/problems.json

# Compile the 4,096-point 2D Kelvin ship-wake kernel to standalone C99 & Apple Metal
lam compile -corpus lam_kochin/kochin.lam -problems lam_kochin/bench_k5_4096.json \
  -entry k5_kelvin_wake -out /tmp/kelvin_metal

# Compile the 17-dispatch 3D two-phase interFoam GPU layup schedule
lam pipeline -corpus lam_interfoam/interfoam.lam -problems lam_interfoam/problems.json \
  -schedule "if2_mom_sa_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson:12,if1a_cicsam_limiters:1,if1b_cicsam_advance:1,if5_vel_correct:1" \
  -resize-arrays 102400 -out /tmp/interfoam_dambreak

# Rebuild the interactive HTML showcase (docs/index.html)
python3 scripts/build_gh_pages.py
```

---

## Headline Results Summary ([Full Scorecard & Analysis → `docs/CFD.md`](docs/CFD.md))

Benchmarked on a fanless 2020 base Apple M1 laptop (`68.25 GB/s` unified DRAM bandwidth):

- **`8.4×–25.2×` faster** 3D wave resistance & 2D Kelvin wakes than the external `Chine` Swift + GCD + Apple MLX reference (`1.80 ms` vs. `18.95 ms`).
- **`10.10 ms` 3D mesh wave-drag gradients** across all `3,072` vertex partials (`0` manual AD lines, cutting hull wave drag **`-28.4%`** at constant displacement; **`10.4×` faster** than 1-core C99 reverse AD at `105.3 ms`, and **`763×–1,512×` faster** than `1,024`-pass 8-core CPU forward-mode `Dual3` AD).
- **`30.6–57.4 GB/s` (`45%–84%` of M1 DRAM bandwidth)** effective logical buffer throughput across `0.22M–1.11M`-cell 3D DRAM-resident grids (and **`60.43M` full 17-stage cell time-steps/sec = `1.03 billion` sub-kernel cell dispatches/sec** on the cache-assisted `102k`-cell dam-break grid).
- **`59.9–68.4 GB/s` (`87.7%–100.2%` logical M1 DRAM bandwidth, `245–280 MLUPS`)** single-phase 3D `D3Q19` Hybrid Regularized LBM + Vreman/WALE LES (`lam_les`), cutting same-grid $Re = 1600$ **3D Taylor–Green Vortex** kinetic-energy RMSE vs. `256³`-equivalent spectral DNS by **`16.5×–17.1×` on `128³`** (`0.00167–0.00174` vs. `0.02858` in `128³` SA-URANS; `4.5×–4.9×` on `64³`, and `25.6×` under no-SGS HRR on smooth periodic `128³`) and keeping time-averaged hydrofoil wingtip vortex cores at or below the `2.0`-cell (`r_c / C ≤ 0.091`) grid floor across $2.0\text{–}3.5\thinspace C$ (**`≥ 2.8×–3.6×` tighter** than SA-URANS's `0.256–0.324 C`, `75×–88×` lower core eddy viscosity) to isolate Betz inward vortex roll-up ($2\lvert y_c - y_{\text{mid}}\rvert/b \to 0.62\text{–}0.75$, `-28.8%` to `-33.1%` time-averaged tandem stabilizer lift) for `Chine` calibration.
- **`0.64`-cell** water–air interface sharpness on $128^3 = 2.10\text{M}$ cells (`19.7×` lower $L_1$ shape error than Donor Upwind), **`11.7×` lower spurious free-surface eddy viscosity** (`83.5%` vs. `68.0%` 3-period Stokes wave energy retention) under switchable Vreman (2004) LES (`@if2_mom_les_predict`, `+9.1%–15.4%` GPU step time), and agreement with **Martin & Moyce (1952)** surge-front kinematics and the official 1,000 Hz **SPHERIC Test 2 / MARIN (Kleefsman et al., 2005)** wave-tank gauges (`4.9–5.3 mm` RMSE on reservoir probe `H4`, `12.2–14.4 mm` RMSE on upstream probe `H2`, and **`9.74 kPa` Vreman-LES / `9.21 kPa` SA** simulated `P1` impact peak vs. `9.76 kPa` 25 ms-averaged / `11.24 kPa` raw 1 kHz lab peak).
- **Coupled 6-DOF 3D Vessel-in-Waves Seakeeping & Analytic `SE(3)` SDF Smooth Cut-Cells (`lam_seakeeping`):** Eliminates `5.3×` binary voxel staircase heave-stiffness spikes (`[8,951, 12,675] N/m` vs. `[5,886, 31,147] N/m`), recovers `5.0°`-roll metacentric stiffness $C_{44}$ to **`-4.8%`** (`131.98` vs. exact `138.70 N·m/rad`, vs. `-22.0%` binary voxel error), and cuts spurious pitch/roll hydrostatic forces **`3.3×–8.0×`**; runs `15` coupled 2-DOF + 6-DOF wave-tank & wide-basin simulations (`343,174` 3D Metal dispatches at **`277.1–282.1 MDUPS`**, `9.81 ms/step` at `102k` cells and `15.10 ms/step` at `164k` cells, **`12.5×` 1-core C99**), validating **Journée (1992) Wigley Hull IV** head-wave RAOs (`1.0%–7.9%` vs. STF), **calm-water free roll decay** ($T_{n,\phi} = 1.476\text{ s}$ vs. `1.503 s` analytical, **`1.91×` higher roll damping** $\zeta_\phi = 0.0818$ on the equal-displacement flared hard-chine V-hull), and **unlocked 6-DOF oblique & beam-wave RAOs** ($\beta = 180^\circ, 135^\circ, 90^\circ$, where the flared hard-chine hull cuts beam-sea resonant Roll RAO **`-61.6%`** and head-wave added drag **`-44.3%`**).
