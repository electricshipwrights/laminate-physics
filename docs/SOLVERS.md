# Laminate Physics — Solver Feature Matrix

**Legend:** `✓` validated / reliable · `≈` trends / uncalibrated · `◐` partial / restricted · `△` low absolute accuracy · `·` not supported

Reflects **`main`** (including MG-PCG Poisson, coupled VOF/velocity stepping, PR #70 seakeeping GPU optimizations, hybrid hull+H105 foil FSI, exact `SA-noft2` URANS, PR #67 `lam_hydro` hardening, and fixed `k5` Kelvin wake amplitude). All solver rows omit the `lam_` prefix (`hydro` = `lam_hydro`, etc.); support libraries (`lam_sdf_brick`, `lam_sdf_foil`) and passive VOF advection testbeds (`lam_vof`) are omitted from the solver matrix. All runtimes were measured live on **`origin/main`** on an **Apple M4 Max** (Metal GPU or 1-core `clang -O3` C99).

---

## 1. Geometry Input

| Solver | Poly | Quad | Wake | Brick | Foil |
|---|:---:|:---:|:---:|:---:|:---:|
| `hydro` | ✓ | · | · | · | · |
| `kochin` | · | ✓ | ✓ | · | · |
| `kochin_ad` | · | ✓ | ✓ | · | · |
| `froude` | · | ✓ | ✓ | · | · |
| `rankine` | · | ✓ | · | · | · |
| `wave_ib` | · | · | · | ✓ | · |
| `urans` | · | · | · | ✓ | ✓ |
| `les` | · | · | · | ✓ | ✓ |
| `interfoam` | · | · | · | ✓ | ✓ |
| `seakeep` | · | · | · | ✓ | ✓ |
| `sk_ad` | · | · | · | ✓ | ✓ |

- **Poly:** 2D station polygons (`8` verts/station; `9` fixed or runtime `[S]`).
- **Quad / Wake:** 3D body quad panels (`rankine` also couples these to a 2D Dawson free-surface panel patch) and 3D lifting-wake strips.
- **Brick / Foil:** C¹ B-spline SDF brick (single, 4-brick CSG atlas, or format-v2 two-level sparse-fine + coarse) and analytic 3D H105 hydrofoil/strut SDF (`urans`, `les`, `interfoam`, `seakeep` and `sk_ad` all take a two-level hull brick + up to 4 H105 foils). `urans`, `les` and `interfoam` read them through their `*_sdf` kernels (PR #77); their original kernels take a whole-cell solid mask instead, and most of their results below come from those.

---

## 2. Degrees of Freedom (DOF) & Differentiability

| Solver | 0DOF | 1DOF | 2DOF | Heel | 6DOF | AD:Pos | AD:Shp |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `hydro` | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ |
| `kochin` | ✓ | · | · | · | · | · | ✓ |
| `kochin_ad` | ✓ | · | · | · | · | · | ✓ |
| `froude` | ◐ | · | · | · | · | · | ✓ |
| `rankine` | ✓ | · | ◐ | · | · | ✓ | ✓ |
| `wave_ib` | ✓ | · | ✓ | · | · | ✓ | ✓ |
| `urans` | ✓ | · | · | · | · | · | · |
| `les` | ✓ | · | · | · | · | · | · |
| `interfoam` | ✓ | · | · | · | · | · | · |
| `seakeep` | ✓ | ✓ | ✓ | ✓ | ✓ | · | · |
| `sk_ad` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

- **1DOF / 2DOF / Heel:** Sinkage (`g3`), coupled sinkage+trim (`g5/g6/m2`, `r5`, `wave_ib_equilibrium`), and parallel heel sweeps (`g5/g6`). `rankine` `r5` is `◐` (converges most reliably at low-to-moderate `Fn ≈ 0.28–0.30`; falls back to `m2` at higher `Fn`).
- **6DOF:** `seakeep 6DOF` unlocks any subset via `dof_mask` + soft mooring; `sk_ad` does the same inside the differentiable rollout (`sk_evolve_two_level_6dof_{f64,f32}`, PRs #66 and #80). `froude` is `◐` (matrix assembly kernels only).

---

## 3. Cases & Physical Regimes Allowed

| Solver | V=0 | Calm | FS | Wake | Foil | 1-Ph | 2-Ph | RegW | IrrW | Turb |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `hydro` | ✓ | · | ◐ | · | · | · | · | · | · | · |
| `kochin` | · | ✓ | ◐ | ✓ | ✓ | · | · | · | · | · |
| `kochin_ad` | · | ✓ | ◐ | ✓ | ✓ | · | · | · | · | · |
| `froude` | · | ✓ | ◐ | ✓ | ✓ | · | · | · | · | · |
| `rankine` | · | ✓ | ◐ | · | ◐ | · | · | · | · | · |
| `wave_ib` | · | ✓ | ◐ | · | ◐ | · | · | · | · | · |
| `urans` | · | ✓ | · | ✓ | ✓ | ✓ | · | · | · | ✓ |
| `les` | · | ✓ | · | ✓ | ✓ | ✓ | · | · | · | ✓ |
| `interfoam` | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ | · | ✓ |
| `seakeep` | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ | ✓ | ◐ |
| `sk_ad` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · |

- **V=0 / Calm:** Zero-speed static/sloshing/roll-decay vs. calm-water forward speed (`V > 0`).
- **FS / Wake:** Free surface (`◐` = flat waterplane or linearized/Froude waves; `✓` = full nonlinear 2-phase VOF) and lifting wakes/circulation (`✓` = explicit trailing Kutta strips or viscous vorticity shedding; `rankine`/`wave_ib` have no lifting wakes).
- **Foil / 1-Ph / 2-Ph:** Hydrofoils (`rankine` & `wave_ib` `◐` = non-lifting only); single-phase viscous vs. two-phase VOF.
- **RegW / IrrW / Turb:** Regular Stokes waves, JONSWAP irregular seas, and turbulence closure (`urans`: exact `SA-noft2`; `les`/`interfoam`: Vreman/WALE LES; `seakeep 6DOF`: `◐` Egorov-SA surrogate).
- **Hard limits:** `wave_ib` requires `nx ≤ 512`; `interfoam` & `seakeep 6DOF` clamp velocity components to `±7.5 m/s`.

---

## 4. Predicted Forces & Outputs

| Solver | Hydr | R_W | Sq/T | Lift | Drag | Slam | Wv ζ | RAOs | Drft |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `hydro` | ✓ | · | ◐ | · | · | · | · | · | · |
| `kochin` | · | ✓ | · | · | · | · | ✓ | · | · |
| `kochin_ad` | · | ✓ | · | · | · | · | · | · | · |
| `froude` | · | · | · | · | · | · | · | · | · |
| `rankine` | · | ≈ | ◐ | ◐ | · | · | ✓ | · | · |
| `wave_ib` | · | ≈ | ≈ | ◐ | ≈ | · | ≈ | · | · |
| `urans` | · | · | · | △ | △ | · | · | · | · |
| `les` | · | · | · | △ | △ | · | · | · | · |
| `interfoam` | · | · | · | ≈ | ≈ | ≈ | ✓ | · | · |
| `seakeep` | ✓ | ≈ | ≈ | · | ≈ | · | ≈ | ≈ | ≈ |
| `sk_ad` | ≈ | · | · | · | ≈ | · | · | △ | · |

### Notes Behind `≈`, `◐`, and `△` Entries
- **`hydro`:** Polygon-exact (`2.7e-16` vs. Scribanti), 8-vert sections lose ~2.8% on smooth hulls; `Sq/T` is `◐` because it balances static or externally prescribed loads only (light-draft `m2` & `g5`/`g6` bracketing hardened in PR #67).
- **`kochin` / `ad`:** `R_W` matches Michell to `0.38%` (thin hull) + cat `τ`, `2.5e-7` AD parity; `k5` Kelvin wake amplitude & phase fixed on `main`. Inviscid thin-ship theory only.
- **`froude`:** Exact `(B, C)` influence matrices & Jacobians (`7.4e-14` near-field), not forces.
- **`rankine`:** Dispersion matches Kelvin/Lamb (`0.15–3.4%`); in-kernel `r5` matches Series 64 sinkage (`+1.84%` vs `1.80% T` EFD) at `Fn=0.30`, but coupled `m2` shows `0.6–1.1°` trim error & wrong sinkage sign at `Fn ≥ 0.45` (`◐`). Bare potential `C_w` is `0.67–0.86×` EFD (`≈`), and `F_z` is non-lifting squat only (`◐`).
- **`wave_ib`:** Computes `R_W`, `R_p`, `F_z`, `M_y`, and 2-DOF trim with validation gates wired in PR #44 (`≈`, inviscid non-lifting, `nx ≤ 512`).
- **`urans` / `les`:** `urans` uses exact `SA-noft2` + 3D vorticity + HRR; `les` nails 3D TGV energy decay (`0.0011–0.0017` RMSE vs. DNS) and tip-vortex roll-up / relative tandem downwash (`-29%` to `-33%`). **Both** are `△` on foil `Lift`/`Drag` because coarse `C = 22`-cell staircase bounce-back walls severely under-predict absolute `C_L` (`~0.10` LES / `~0.30` SA at `8°`). The newer SDF kernels use curved walls + a Spalding wall model, but drag is not calibrated yet (`urans` submerged Wigley `40–91%` above the friction line).
- **`interfoam`:** Matches MARIN gauges `H4`/`H2` (`5.5–5.9 mm` / `13.9–15.0 mm` RMSE) and 25 ms-average `P1` slamming peak (`8.93` LES / `8.44` SA vs. `9.76 kPa`, i.e. `-8.5%` / `-13.6%`, so `Slam` is `≈` because the default SA model misses the 10% target; plateau `0.51–0.56 kPa`) with 4-level MG-PCG (`if4_prgh_poisson_pcg`), coupled `if5_vof_vel_step`, and Spalding (1961) wall-law shear (exact Newton's 3rd law in `if6_two_phase_forces`). Also includes an SDF cut-cell + Spalding pipeline (`if0_sdf`–`if6_sdf`) with face openings sampled from the SDF once per geometry update, with sheets thinner than about a cell sealed (Wigley settled `C_T ≈ 0.0053–0.0061` vs. an estimated `0.0049`, not shown to converge; sideways shifts of up to half a cell change it by `19%` / `3%` at 1x / 2x with SA; H105+strut settled `L/D` = `0.91` / `1.41` / `1.73` / `1.77` at 1x / 2x / 3x / 4x, i.e. `16` / `32` / `48` / `64` cells per chord, so use at least `48` for this foil; no experiment to compare with; MARIN `P1` `10.2` SA / `11.1` LES kPa, dependent on box position).
- **`seakeep 6DOF`:** Smooth cut-cells match hydrostatics (`C_44` `-4.8%`, `F_z` `+2%`) and free roll period (`T_n` `-4.5%`), with 4-level MG-PCG & coupled `sk5_vof_vel_step`. Wave outputs (`RAOs`, `R_W`, `Sq/T`, `Drag`, `Wv ζ`, `Drft`) are `≈`: checked against an in-repo STF fit (no EFD yet) on coarse `dx = 5 cm` grids (`H_s` 81–91% at midship).
- **`sk_ad`:** Still water stays at rest (`<4e-4 N`), quadratic drag scaling (`U^1.98`), 4-level MG-PCG, hybrid hull+H105 foils & wave forcing, and exact `@grad` (`≤ 2.5e-8` vs. FD; native `f32` `@grad` kernels for Metal since PR #80, gradient cosine `0.9999999` vs. `F64`), but laminar only on coarse/medium grids (`≈`). With 6-DOF motion (PR #66), upright Wigley buoyancy is `7.1%` high and roll period `8.6%` long at `dx = 8 cm`; head-wave heave/pitch are `52%`/`56%` below in-repo STF at `dx = 22 cm` (`△`, smoke test only).

---

## 5. Validation Status

| Solver | Tow-Tank / Lab EFD | Analytic / DNS / Cross-Code | Key Benchmarks Checked |
|---|:---:|:---:|---|
| `hydro` | ◐ | ✓ | Static hull tables: Southampton NPL 10-model R71 (`Cb < 4%`) & Athena 5365; exact Scribanti (`2.7e-16`), Wigley, `@grad` FD |
| `kochin` | ≈ | ✓ | Kajitani (1983) Wigley & Molland (1994) NPL 4b cat `τ` (`≤15%` EFD gate); exact Michell (`0.38%`), `k5` Kelvin Green's fn, `Chine` (`≤2%`) |
| `kochin_ad` | · | ✓ | Primal parity vs. `k4` & `Chine` (`3.5e-7`); `@grad` within `2.55e-7` of 64-bit central FD (`AD1`) |
| `froude` | · | ✓ | Exact Katz–Plotkin / Hess–Smith panel potential (`7.4e-14`), Wieselsberger duality (`A2`), `Dual2`/`@grad` FD |
| `rankine` | ≈ | ✓ | Kajitani Wigley (`0.67–0.86×`), NPL 4b cat `τ` (`1.9–19%`), Athena, Series 64 (`r5` sink `2.2%` at `Fn=0.30`, `0.6–1.1°` trim gap `Fn≥0.45`); Kelvin/Lamb dispersion (`0.15–3.4%`) |
| `wave_ib` | ◐ | ≈ | EFD gates wired (`validate_wave_ib.py`: Kajitani, NPL 4b, Athena, Series 64), benches 4–7 need local bricks & `W1` gates not yet all met; Michell (`R_W` `20–38%` upwind damping) |
| `urans` | · | ◐ | Exact `SA-noft2` properties (zero irrotational-strain production, `f_w`, C99/Metal parity); no tow-tank/wind-tunnel EFD or DNS force validation yet (`U1` pending) |
| `les` | · | ✓ | 256³-eq DNS 3D Taylor–Green Vortex (`Re=1600`, `0.0011–0.0017` KE RMSE) + SA/`Chine` tandem wake; no foil EFD yet |
| `interfoam` | ✓ | ✓ | **SPHERIC Test 2 / MARIN (Kleefsman 2005)** 1 kHz tank: `H4` (`5.5–5.9 mm`), `H2` (`13.9–15.0 mm`), 25 ms-average `P1` peak `8.93` LES / `8.44` SA vs. `9.76 kPa` (`-8.5%` / `-13.6%`), plateau `0.51–0.56 kPa`; Stokes wave energy (`97.7%` 3T w/ LES), amplitude `86.9%` |
| `seakeep` | · | ≈ | Analytic Wigley hydrostatics (`C_44 -4.8%`), free roll `T_n` (`-4.5%`), JONSWAP wave superposition, & in-repo STF RAOs (within `~15%` for `λ/L ≥ 1`); no Journée tow-tank EFD comparison yet (`S1` pending) |
| `sk_ad` | · | ✓ | Exact freestream (`<1e-12 N`), still-water rest (`<4e-4 N`), `z_ref` invariance, `U^1.98` finite-Re drag scaling, `@grad` FD parity (fixed hull `1.3e-11–2.5e-8`, 6-DOF `≤1.75e-7`), free roll `T_n` (`+8.6%`); buoyancy `+7.1%` and coarse head-wave RAOs `52–56%` low; no EFD yet |

---

## 6. Typical Useful Run Time (Apple M4 Max, `origin/main`)

| Solver | Wall Time | Backend | What That Run Is |
|---|---:|---|---|
| `hydro` | **`~6 ms`** | Metal (`df64`) | 4,096-angle 2-DOF `GZ` curve (`5.18 ms` GPU / `5.79 ms` wall; `47.3 ms` C99) |
| `kochin` | **`~5 ms`** | Metal (`df64`) | 256 panels + 32 wakes × 1,024 modes + 4,096-pt Kelvin wake (`4.5 ms` GPU / `5.3 ms` wall) |
| `kochin_ad` | **`~14 ms`** | Metal (`df64`) | Full 3,072-vertex `@grad` pullback (`12.3 ms` GPU / `14.2 ms` wall; `~0.15 s` GPU for 10 iters) |
| `froude` | **`~1.3 ms`** | Metal (`f32`) | `806×806` far + `19.5k` near + `806×19` wake (`0.39 ms` GPU / `1.28 ms` wall) |
| `rankine` | **`~0.23 s`** | 1c C99 (`F64`) | 1 steady `r4` Wigley solve (`M=784`; `~0.9 s` for 2-DOF `r5` eq.) |
| `wave_ib` | **`~1.5 s`** | Metal (`df64`) | 1 stretched-grid SDF solve (`62k–69k` cells, warm PSO: `1.21–1.74 s`) |
| `urans` | **`~0.3 s`** | Metal (`f32`) | 1,800 steps (`7 C` flow-through, `221k` cells, `1,309 MLUPS`) |
| `les` | **`~0.5 s`** | Metal (`f32`) | 2,600-step time-averaged tandem foil wake (`332k` cells, `1,906 MLUPS`) |
| `interfoam` | **`~3.3 s`** | Metal (`f32`) | `1.11M` breaking hydrofoil (`480` st, `2,745 MDUPS`; `~6.4 s` `573k` MARIN `2k` st) |
| `seakeep` | **`~12 s`** | Metal (`f32`) | Full 60 s irregular sea (`12k` st, `102k` tank `8.2 s` GPU / `164k` basin `12.1 s` GPU; `~1 s` regular) |
| `sk_ad` | **`~15 s`** | 1c C99 (`F64`) | 8-iter `@grad` 3D shape opt (`24×12×12`, `194 ms` primal / `0.78 s` VJP; `12.4 s` multi-threaded); 2-phase trim opt `24.2 s` (`21.3 s` multi-threaded) |
