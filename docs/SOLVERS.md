# Laminate Physics — Solver Feature Matrix

**Legend:** `✓` supported & reliable · `~` partial / caveated (see notes) · `·` not supported

Reflects **`main`** (including MG-PCG Poisson, coupled VOF/velocity stepping, hybrid hull+H105 foil FSI, exact `SA-noft2` URANS, and fixed `k5` Kelvin wake amplitude). All solver rows omit the `lam_` prefix (`hydro` = `lam_hydro`, etc.). Timings are on a 2020 base **Apple M1** (`68.25 GB/s`), **Apple M4 Max** (newer irregular-sea runs), or **1-core `clang -O3` C99**; some historical M1 JSON benchmarks predate v2.

---

## 1. Geometry Input

| Solver | Poly | Quad | Wake | FS | Vox | AnSDF | Brick | Foil |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `hydro` | ✓ | · | · | · | · | · | · | · |
| `kochin` | · | ✓ | ✓ | · | · | · | · | · |
| `ad` | · | ✓ | ✓ | · | · | · | · | · |
| `froude` | · | ✓ | ✓ | · | · | · | · | · |
| `rankine` | · | ✓ | · | ✓ | · | · | · | · |
| `wave_ib` | · | · | · | · | · | · | ✓ | · |
| `urans` | · | · | · | · | ✓ | · | · | · |
| `les` | · | · | · | · | ✓ | · | · | · |
| `vof (1/2)` | · | · | · | · | · | · | · | · |
| `vof (3)` | · | · | · | · | · | · | ✓ | · |
| `interfoam` | · | · | · | · | ✓ | · | · | · |
| `seakeep 6DOF` | · | · | · | · | · | ✓ | ✓ | ✓ |
| `seakeep FSI` | · | · | · | · | · | · | ✓ | ✓ |
| `sdf_brick` | · | · | · | · | · | · | ✓ | · |
| `sdf_foil` | · | · | · | · | · | · | ~ | ✓ |

- **Poly:** 2D station polygons (`8` verts/station; `9` fixed or runtime `[S]`).
- **Quad / Wake / FS:** 3D body quad panels, 3D lifting-wake strips, 2D curvilinear free-surface panels.
- **Vox:** Binary Cartesian solid mask (`urans` also requires wall distance `d_w`; `les` & `interfoam` do not).
- **AnSDF / Brick / Foil:** Analytic Wigley/chine SDF; C¹ B-spline SDF brick (single, 4-brick CSG atlas, or format-v2 two-level sparse-fine + coarse); analytic 3D H105 hydrofoil/strut SDF (both `seakeep 6DOF` and `seakeep FSI` support hybrid two-level hull brick + up to 4 H105 foils). `vof (1/2)` runs on an empty periodic box.

---

## 2. Degrees of Freedom (DOF) & Differentiability

| Solver | 0DOF | 1DOF | 2DOF | Heel | 6DOF | AD:Pos | AD:Shp |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `hydro` | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ |
| `kochin` | ✓ | · | · | · | · | · | ✓ |
| `ad` | ✓ | · | · | · | · | · | ✓ |
| `froude` | ~ | · | · | · | · | · | ✓ |
| `rankine` | ✓ | · | ~ | · | · | ✓ | ✓ |
| `wave_ib` | ✓ | · | ✓ | · | · | ✓ | ✓ |
| `urans` | ✓ | · | · | · | · | · | · |
| `les` | ✓ | · | · | · | · | · | · |
| `vof (1/2)` | ✓ | · | · | · | · | · | · |
| `vof (3)` | ✓ | · | · | · | · | ✓ | ✓ |
| `interfoam` | ✓ | · | · | · | · | · | · |
| `seakeep 6DOF` | ✓ | ✓ | ✓ | ✓ | ✓ | · | · |
| `seakeep FSI` | ✓ | · | · | · | · | ✓ | ✓ |
| `sdf_brick` | · | · | · | · | ~ | ✓ | ✓ |
| `sdf_foil` | · | · | · | · | ~ | ✓ | ✓ |

- **1DOF / 2DOF / Heel:** Sinkage (`g3`), coupled sinkage+trim (`g5/g6/m2`, `r5`, `wave_ib_equilibrium`), and parallel heel sweeps (`g5/g6`). `rankine` `r5` is `~` (reliable at low `Fn ≈ 0.28–0.30`; falls back to `m2` at higher `Fn`).
- **6DOF:** `seakeep 6DOF` unlocks any subset via `dof_mask` + soft mooring. `sdf_brick` / `sdf_foil` are `~` (geometry query at any `SE(3)` pose, not a body integrator). `froude` is `~` (matrix assembly kernels only).
- **AD:Pos / AD:Shp:** Reverse-mode `@grad` (or `Dual2` in `froude`) wrt pose, vertices, SDF brick coeffs, and H105 foil parameters.

---

## 3. Cases & Physical Regimes Allowed

| Solver | Stat | Stdy | Cat | Foil | 1-Ph | 2-Ph | RegW | IrrW | Turb |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `hydro` | ✓ | · | ✓ | · | · | · | · | · | · |
| `kochin` | · | ✓ | ✓ | ✓ | · | · | · | · | · |
| `ad` | · | ✓ | ✓ | ✓ | · | · | · | · | · |
| `froude` | · | ✓ | ✓ | ✓ | · | · | · | · | · |
| `rankine` | · | ✓ | ✓ | ~ | · | · | · | · | · |
| `wave_ib` | · | ✓ | ✓ | ~ | · | · | · | · | · |
| `urans` | · | ✓ | · | ✓ | ✓ | · | · | · | ✓ |
| `les` | · | ✓ | · | ✓ | ✓ | · | · | · | ✓ |
| `vof (1/2)` | · | · | · | · | · | ~ | · | · | · |
| `vof (3)` | · | · | ✓ | · | · | ~ | · | · | · |
| `interfoam` | · | ✓ | · | ✓ | · | ✓ | ✓ | · | ✓ |
| `seakeep 6DOF` | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ | ✓ | ~ |
| `seakeep FSI` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · |

- **Stat / Stdy / Cat / Foil:** Calm hydrostatics or roll decay; steady/towing forward speed; catamarans (`demihullOffset` or multi-block FS); hydrofoils (`rankine` & `wave_ib` are `~`: submerged non-lifting only, no Kutta wakes).
- **1-Ph / 2-Ph:** Single-phase viscous flow vs. two-phase `833:1` / `1000:1` water–air VOF (`vof` is `~`: passive scalar advection only).
- **RegW / IrrW:** Regular 2nd-order Stokes waves & JONSWAP irregular seas (`seakeep 6DOF` via 4-wall basin; `seakeep FSI` via decoupled `bcTag` + `spongeW` + `SkCutWave`/`SkCutSeaComp`).
- **Turb:** `urans` runs exact `SA-noft2` (1992) vorticity-driven URANS + HRR; `les` & `interfoam` (`@if2_mom_les_predict`) run Vreman/WALE LES; `seakeep 6DOF` runs an Egorov-damped SA surrogate (`~`).
- **Hard limits:** `wave_ib` requires `nx ≤ 512`; `interfoam` & `seakeep 6DOF` clamp velocity components to `±7.5 m/s`.

---

## 4. Forces & Quantities Reliably Predicted

| Solver | Hydr | R_W | Sq/T | Lift | Drag | Slam | Wv ζ | RAOs | Drft |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `hydro` | ✓ | · | ~ | · | · | · | · | · | · |
| `kochin` | · | ✓ | · | · | · | · | ✓ | · | · |
| `ad` | · | ✓ | · | · | · | · | · | · | · |
| `froude` | · | · | · | · | · | · | · | · | · |
| `rankine` | · | ~ | ~ | ~ | · | · | ✓ | · | · |
| `wave_ib` | · | ~ | ~ | ~ | ~ | · | ~ | · | · |
| `urans` | · | · | · | ~ | ~ | · | · | · | · |
| `les` | · | · | · | ~ | ~ | · | · | · | · |
| `vof (1/2, 3)` | · | · | · | · | · | · | · | · | · |
| `interfoam` | · | · | · | ~ | ~ | ✓ | ✓ | · | · |
| `seakeep 6DOF` | ✓ | ~ | ~ | · | ~ | · | ~ | ~ | ~ |
| `seakeep FSI` | ✓ | · | · | · | ~ | · | · | · | · |

### Caveats Behind `~` Entries
- **`hydro`:** Polygon-exact (`2.7e-16` vs. Scribanti), but 8-vert sections lose ~2.8% on smooth hulls; `m2` slows or faults at very light drafts; `g5`/`g6` run 12 fixed Pegasus steps without a convergence certificate.
- **`kochin` / `ad`:** `R_W` matches Michell to `0.38%` (thin hull) and captures cat `τ`, with `2.5e-7` AD accuracy; `k5` Kelvin wake amplitude & phase are fixed on `main`. Inviscid thin-ship theory only.
- **`froude`:** Exact `(B, C)` influence matrices & Jacobians (`7.4e-14` near-field), not forces.
- **`rankine`:** Dispersion matches Kelvin/Lamb (`0.15–3.4%`), but bare potential `C_w` is `0.67–0.86×` EFD on Wigley, NPL `τ` is `13–18%` off at `S/L = 0.2, 0.5`, and `r5` works best at low `Fn`.
- **`wave_ib`:** Computes `R_W`, `R_p`, `F_z`, `M_y`, and 2-DOF trim with validation gates wired in PR #44; inviscid non-lifting potential flow (`nx ≤ 512`), less mature than `kochin`/`rankine` on general hulls.
- **`urans` / `les`:** `urans` now uses exact `SA-noft2` + 3D vorticity + HRR; `les` nails 3D TGV energy decay (`0.0011–0.0017` RMSE vs. DNS) and tip-vortex roll-up / relative tandem downwash (`-29%` to `-33%`). **Both** under-predict foil `C_L` on coarse `C = 22`-cell staircase grids (`~0.10` LES / `~0.30` SA at `8°`).
- **`interfoam`:** Matches MARIN gauges `H4`/`H2` (`4.9–14.4 mm` RMSE) and `P1` slamming peak (`9.74` LES vs. `9.76 kPa`). Now includes 4-level MG-PCG Poisson (`if4_prgh_poisson_pcg` to `≤ 1e-6`), coupled frozen-flux `if5_vof_vel_step`, and consistent no-slip wall shear; binary voxel walls and `±7.5 m/s` clamps remain limits for high-speed streamlined bodies.
- **`seakeep 6DOF`:** Smooth cut-cells match hydrostatics (`C_44` `-4.8%`, `F_z` `+2%`) and roll period (`T_n` `-1.8%`), now with 4-level MG-PCG (`sk4_prgh_poisson_pcg`) and coupled `sk5_vof_vel_step`. **Caveats:** RAOs checked only against an in-repo STF fit (no EFD yet), `dx = 5 cm` damps short waves (`H_s` 81–91% at midship), cut-cell VOF omits `1/(1 - χ)`, host acceleration filter slightly biases roll damping upward.
- **`seakeep FSI`:** Exact hydrostatic rest (`3.8e-4 N`), quadratic drag scaling (`U^1.94`), 3-level MG-PCG, hybrid hull+H105 foils & wave forcing, and exact `@grad` (`≤ 2.5e-8` vs. FD), but laminar only on coarse/medium optimization grids.

---

## 5. Approximate Speed & Precision

| Solver | Prec | Scale | Speed (M1 GPU / M4 Max / 1c C99) |
|---|:---:|---|---|
| `hydro` | `F64` | 4k 2-DOF / `S=31` | M1: `1.25 ms` *(v1)*; C99: `81 ms` (`g5`), `~100 ms` (`m2`) |
| `kochin` | `F64` | 256p + 32w × 1024m | M1: `1.2–1.8 ms` *(v1)*; C99: `34–103 ms` |
| `ad` | `F64/32` | 3,072 partials | M1: `10.1 ms` *(v1)*; C99: `105 ms`; `4.7 s` / 10 L-BFGS |
| `froude` | `F32` | `M×N` + ~3% near | Timed in external `Chine` (`10–15×` cheaper far-field) |
| `rankine` | `F64` | `M ≈ 784–1,088` | ~secs single solve (`O(M³)` LU); `r5`: ~tens of secs |
| `wave_ib` | `F64` | ~50k–200k 3D | ~secs single solve (BiCGSTAB); `eq`: ~tens of secs |
| `urans` | `F32` | 221k / `128³` cells | M1: `0.69–0.85` / `12.4 ms`/st; C99: `11.5 ms` @ 221k |
| `les` | `F32` | 221k / `128³` cells | M1: `0.79–0.89` / `11.8 ms`/st; C99: `14.5 ms` @ 221k |
| `vof (1/2)` | `F32` | `128³` (2.1M cells) | M1: `~17.8 ms`/sub-st (`235 MDUPS`, `34.6×` C99) |
| `interfoam` | `F32` | 102k / 573k / 1.1M | M1: `1.7–5` / `37–40` / `61–70 ms`/st (`14–31×` C99) |
| `seakeep 6DOF` | `F32` | 102k / 164k cells | M1: `9.8` / `15.1 ms`/st; **M4 Max:** `2.0` / `3.6 ms`/st |
| `seakeep FSI` | `F64` | `24×12×12` (3.5k) | C99: `168 ms` fwd / `984 ms` VJP (`5.9×` primal) |
| `sdf_brick` | `F32/64` | 102k pts / 1 frame | M1: `< 1 ms` query / `~10–50 ms` render; `< 1 min` bake |
| `sdf_foil` | `F32/64` | 102k pts (OBB) | Few ms culled (high ALU inside OBB only) |
