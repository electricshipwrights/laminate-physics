# Laminate Physics — Solver Feature Matrix

**Legend:** `✓` validated / reliable · `≈` trends / uncalibrated · `◐` partial / restricted · `△` low absolute accuracy · `·` not supported

Reflects **`main`** (including MG-PCG Poisson, coupled VOF/velocity stepping, hybrid hull+H105 foil FSI, exact `SA-noft2` URANS, PR #67 `lam_hydro` hardening, and fixed `k5` Kelvin wake amplitude). All solver rows omit the `lam_` prefix (`hydro` = `lam_hydro`, etc.). Timings are on a 2020 base **Apple M1** (`68.25 GB/s`), **Apple M4 Max** (newer irregular-sea runs), or **1-core `clang -O3` C99**; some historical M1 JSON benchmarks predate v2.

---

## 1. Geometry Input

| Solver | Poly | Quad | Wake | Vox | Brick | Foil |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `hydro` | ✓ | · | · | · | · | · |
| `kochin` | · | ✓ | ✓ | · | · | · |
| `ad` | · | ✓ | ✓ | · | · | · |
| `froude` | · | ✓ | ✓ | · | · | · |
| `rankine` | · | ✓ | · | · | · | · |
| `wave_ib` | · | · | · | · | ✓ | · |
| `urans` | · | · | · | ✓ | · | · |
| `les` | · | · | · | ✓ | · | · |
| `vof (1/2)` | · | · | · | · | · | · |
| `vof (3)` | · | · | · | · | ✓ | · |
| `interfoam` | · | · | · | ✓ | · | · |
| `seakeep 6DOF` | · | · | · | · | ✓ | ✓ |
| `seakeep FSI` | · | · | · | · | ✓ | ✓ |

- **Poly:** 2D station polygons (`8` verts/station; `9` fixed or runtime `[S]`).
- **Quad / Wake:** 3D body quad panels (`rankine` also couples these to a 2D Dawson free-surface panel patch) and 3D lifting-wake strips.
- **Vox:** Binary Cartesian solid mask (`urans` also requires wall distance `d_w`; `les` & `interfoam` do not).
- **Brick / Foil:** C¹ B-spline SDF brick (single, 4-brick CSG atlas, or format-v2 two-level sparse-fine + coarse) and analytic 3D H105 hydrofoil/strut SDF (both `seakeep 6DOF` and `seakeep FSI` support hybrid two-level hull brick + up to 4 H105 foils). `vof (1/2)` runs on an empty periodic box.

---

## 2. Degrees of Freedom (DOF) & Differentiability

| Solver | 0DOF | 1DOF | 2DOF | Heel | 6DOF | AD:Pos | AD:Shp |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `hydro` | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ |
| `kochin` | ✓ | · | · | · | · | · | ✓ |
| `ad` | ✓ | · | · | · | · | · | ✓ |
| `froude` | ◐ | · | · | · | · | · | ✓ |
| `rankine` | ✓ | · | ◐ | · | · | ✓ | ✓ |
| `wave_ib` | ✓ | · | ✓ | · | · | ✓ | ✓ |
| `urans` | ✓ | · | · | · | · | · | · |
| `les` | ✓ | · | · | · | · | · | · |
| `vof (1/2)` | ✓ | · | · | · | · | · | · |
| `vof (3)` | ✓ | · | · | · | · | ✓ | ✓ |
| `interfoam` | ✓ | · | · | · | · | · | · |
| `seakeep 6DOF` | ✓ | ✓ | ✓ | ✓ | ✓ | · | · |
| `seakeep FSI` | ✓ | · | · | · | · | ✓ | ✓ |

- **1DOF / 2DOF / Heel:** Sinkage (`g3`), coupled sinkage+trim (`g5/g6/m2`, `r5`, `wave_ib_equilibrium`), and parallel heel sweeps (`g5/g6`). `rankine` `r5` is `◐` (converges most reliably at low-to-moderate `Fn ≈ 0.28–0.30`; falls back to `m2` at higher `Fn`).
- **6DOF:** `seakeep 6DOF` unlocks any subset via `dof_mask` + soft mooring. `froude` is `◐` (matrix assembly kernels only).

---

## 3. Cases & Physical Regimes Allowed

| Solver | V=0 | Calm | FS | Wake | Cat | Foil | 1-Ph | 2-Ph | RegW | IrrW | Turb |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `hydro` | ✓ | · | ◐ | · | ✓ | · | · | · | · | · | · |
| `kochin` | · | ✓ | ◐ | ✓ | ✓ | ✓ | · | · | · | · | · |
| `ad` | · | ✓ | ◐ | ✓ | ✓ | ✓ | · | · | · | · | · |
| `froude` | · | ✓ | ◐ | ✓ | ✓ | ✓ | · | · | · | · | · |
| `rankine` | · | ✓ | ◐ | · | ✓ | ◐ | · | · | · | · | · |
| `wave_ib` | · | ✓ | ◐ | · | ✓ | ◐ | · | · | · | · | · |
| `urans` | · | ✓ | · | ✓ | · | ✓ | ✓ | · | · | · | ✓ |
| `les` | · | ✓ | · | ✓ | · | ✓ | ✓ | · | · | · | ✓ |
| `vof (1/2)` | · | · | ◐ | · | · | · | · | ◐ | · | · | · |
| `vof (3)` | · | · | ◐ | · | ✓ | · | · | ◐ | · | · | · |
| `interfoam` | ✓ | ✓ | ✓ | ✓ | · | ✓ | · | ✓ | ✓ | · | ✓ |
| `seakeep 6DOF` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ | ✓ | ◐ |
| `seakeep FSI` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · |

- **V=0 / Calm:** Zero-speed static/sloshing/roll-decay vs. calm-water forward speed (`V > 0`).
- **FS / Wake:** Free surface (`◐` = flat waterplane, linearized/Froude waves, or passive interface; `✓` = full nonlinear 2-phase VOF) and lifting wakes/circulation (`✓` = explicit trailing Kutta strips or viscous vorticity shedding; `rankine`/`wave_ib` have no lifting wakes).
- **Cat / Foil / 1-Ph / 2-Ph:** Catamarans (`demihullOffset` or multi-block); hydrofoils (`rankine` & `wave_ib` `◐` = non-lifting only); single-phase viscous vs. two-phase VOF (`vof` `◐` = passive advection only).
- **RegW / IrrW / Turb:** Regular Stokes waves, JONSWAP irregular seas, and turbulence closure (`urans`: exact `SA-noft2`; `les`/`interfoam`: Vreman/WALE LES; `seakeep 6DOF`: `◐` Egorov-SA surrogate).
- **Hard limits:** `wave_ib` requires `nx ≤ 512`; `interfoam` & `seakeep 6DOF` clamp velocity components to `±7.5 m/s`.

---

## 4. Predicted Forces & Outputs

| Solver | Hydr | R_W | Sq/T | Lift | Drag | Slam | Wv ζ | RAOs | Drft |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `hydro` | ✓ | · | ◐ | · | · | · | · | · | · |
| `kochin` | · | ✓ | · | · | · | · | ✓ | · | · |
| `ad` | · | ✓ | · | · | · | · | · | · | · |
| `froude` | · | · | · | · | · | · | · | · | · |
| `rankine` | · | ≈ | ◐ | ◐ | · | · | ✓ | · | · |
| `wave_ib` | · | ≈ | ≈ | ◐ | ≈ | · | ≈ | · | · |
| `urans` | · | · | · | △ | △ | · | · | · | · |
| `les` | · | · | · | △ | △ | · | · | · | · |
| `vof (1/2, 3)` | · | · | · | · | · | · | · | · | · |
| `interfoam` | · | · | · | ≈ | ≈ | ✓ | ✓ | · | · |
| `seakeep 6DOF` | ✓ | ≈ | ≈ | · | ≈ | · | ≈ | ≈ | ≈ |
| `seakeep FSI` | ✓ | · | · | · | ≈ | · | · | · | · |

### Notes Behind `≈`, `◐`, and `△` Entries
- **`hydro`:** Polygon-exact (`2.7e-16` vs. Scribanti), 8-vert sections lose ~2.8% on smooth hulls; `Sq/T` is `◐` because it balances static or externally prescribed loads only (light-draft `m2` & `g5`/`g6` bracketing hardened in PR #67).
- **`kochin` / `ad`:** `R_W` matches Michell to `0.38%` (thin hull) + cat `τ`, `2.5e-7` AD parity; `k5` Kelvin wake amplitude & phase fixed on `main`. Inviscid thin-ship theory only.
- **`froude`:** Exact `(B, C)` influence matrices & Jacobians (`7.4e-14` near-field), not forces.
- **`rankine`:** Dispersion matches Kelvin/Lamb (`0.15–3.4%`); in-kernel `r5` matches Series 64 sinkage (`+1.84%` vs `1.80% T` EFD) at `Fn=0.30`, but coupled `m2` shows `0.6–1.1°` trim error & wrong sinkage sign at `Fn ≥ 0.45` (`◐`). Bare potential `C_w` is `0.67–0.86×` EFD (`≈`), and `F_z` is non-lifting squat only (`◐`).
- **`wave_ib`:** Computes `R_W`, `R_p`, `F_z`, `M_y`, and 2-DOF trim with validation gates wired in PR #44 (`≈`, inviscid non-lifting, `nx ≤ 512`).
- **`urans` / `les`:** `urans` uses exact `SA-noft2` + 3D vorticity + HRR; `les` nails 3D TGV energy decay (`0.0011–0.0017` RMSE vs. DNS) and tip-vortex roll-up / relative tandem downwash (`-29%` to `-33%`). **Both** are `△` on foil `Lift`/`Drag` because coarse `C = 22`-cell staircase bounce-back walls severely under-predict absolute `C_L` (`~0.10` LES / `~0.30` SA at `8°`).
- **`interfoam`:** Matches MARIN gauges `H4`/`H2` (`4.9–14.4 mm` RMSE) and `P1` slamming peak (`9.74` LES vs. `9.76 kPa`) with 4-level MG-PCG (`if4_prgh_poisson_pcg`), coupled `if5_vof_vel_step`, and consistent no-slip wall shear (PR #53). Foil `Lift`/`Drag` are `≈` (binary voxel walls don't resolve `y+ ≈ 1` boundary layers; `±7.5 m/s` clamp).
- **`seakeep 6DOF`:** Smooth cut-cells match hydrostatics (`C_44` `-4.8%`, `F_z` `+2%`) and free roll period (`T_n` `-1.8%`), with 4-level MG-PCG & coupled `sk5_vof_vel_step`. Wave outputs (`RAOs`, `R_W`, `Sq/T`, `Drag`, `Wv ζ`, `Drft`) are `≈`: checked against an in-repo STF fit (no EFD yet) on coarse `dx = 5 cm` grids (`H_s` 81–91% at midship).
- **`seakeep FSI`:** Exact hydrostatic rest (`3.8e-4 N`), quadratic drag scaling (`U^1.94`), 3-level MG-PCG, hybrid hull+H105 foils & wave forcing, and exact `@grad` (`≤ 2.5e-8` vs. FD), but laminar only on coarse/medium grids (`≈`).

---

## 5. Typical Useful Run Time

| Solver | Wall Time | What That Run Is |
|---|---:|---|
| `hydro` | **`~5 ms`** | 4,096-angle 2-DOF `GZ` curve (M1 `df64` GPU; `~15 ms` `m2` F64) |
| `kochin` | **`~2 ms`** | 256 panels + 32 wakes × 1,024 modes + Kelvin wake (M1 GPU*) |
| `ad` | **`~5 s`** | 10-iter L-BFGS wave-drag shape opt (`10 ms`/grad, M1 GPU*) |
| `froude` | **`~10 ms`** | Est. 1 BEM influence-matrix assembly in external `Chine` |
| `rankine` | **`~0.3 s`** | 1 steady `r4` solve (`M=784`, C99); `~1 s` for 2-DOF `r5` eq. |
| `wave_ib` | **`~2 s`** | Est. 1 stretched-grid SDF solve (`~100k` 3D); `~15 s` 2-DOF eq. |
| `urans` | **`~1.5 s`** | 1,800 steps (`7 C` flow-through, `221k` cells, M1 GPU) |
| `les` | **`~3 s`** | 2,600-step time-averaged tandem foil wake (`332k` cells, M1 GPU) |
| `vof (1/2)` | **`~34 s`** | Full `128³` (`2.1M`-cell) 3×-subcycled swirling-sphere cycle (M1 GPU) |
| `vof (3)` | **`~0.5 s`** | Short Revolve `@grad` cut-cell advection rollout (C99) |
| `interfoam` | **`~35 s`** | `1.1M` foil breaking (`480` st, M1 GPU; `~80 s` `573k` MARIN `2k` st) |
| `seakeep 6DOF` | **`~30 s`** | Full 60 s irregular sea (`12k` st, M4 Max; `~10–15 s` regular / `~2.5 min` 60 s on M1) |
| `seakeep FSI` | **`~10 s`** | 8-iter `@grad` shape/trim optimization (`24×12×12`, 1c C99) |
