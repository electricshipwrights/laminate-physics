# Laminate Physics — Solver Feature Matrix

**Legend:** `✓` validated / reliable · `≈` trends / uncalibrated · `◐` partial / restricted · `△` low absolute accuracy · `·` not supported

Reflects **`main`** (including `lam_hullwave` M1–M8 nonlinear σ-grid potential flow, 6-DOF seakeeping / large-angle GZ / roll decay / oblique & deep-water waves, direct steady, optimization-ready 0/2-DOF `@grad`, GPU waterline-clipped surface quadrature & degree-3 harmonic WLS with dry-transom BC, potential-split VLM lifting foils, and `prop_vlm_grad` end-to-end `@grad` cyclic-symmetric propeller VLM in PR #157; `lam_seakeeping` deep-water Journée 1992 EFD validation, `3.20 m` 4-wall irregular basin with `gamma=1.0`, and tank-confinement checks in PRs #141–#143; the 28-dataset / 24-brick Pass 1 & Pass 2 empirical towing-tank & wind-tunnel validation campaigns in PRs #145 and #150; viscous SDF foil fixes & `U1_urans_foil` suite in PRs #149 and #154; the `#103`–`#151` repo-wide performance campaign; MG-PCG Poisson; coupled VOF/velocity stepping; hybrid hull+H105 foil FSI; exact `SA-noft2` URANS; PR #67 `lam_hydro` hardening; and fixed `k5` Kelvin wake amplitude). All solver rows omit the `lam_` prefix (`hydro` = `lam_hydro`, etc.); support CAD/geometry libraries (`lam_sdf_brick` incl. GPU `sdf_mesh_bake.lay`, `lam_sdf_foil`, `lam_hydro/hull_cad.lay` variational B-spline CAD & direct GPU 2×2 Newton SDF baker in PR #173, `lam_hullwave/prop_cad.lay` in PR #163) and passive VOF advection testbeds (`lam_vof`) are omitted from the solver matrix. All runtimes were measured live on **`origin/main`** on an **Apple M4 Max** (Metal GPU or 1-core `clang -O3` C99).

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
| `hullwave` | · | ✓ | ✓ | ✓ | · |
| `hw_ad` | · | ✓ | ✓ | ✓ | · |
| `prop_ad` | · | ✓ | ✓ | · | · |
| `urans` | · | · | · | ✓ | ✓ |
| `les` | · | · | · | ✓ | ✓ |
| `interfoam` | · | · | · | ✓ | ✓ |
| `seakeep` | · | · | · | ✓ | ✓ |
| `sk_ad` | · | · | · | ✓ | ✓ |

- **Poly:** 2D station polygons (`8` verts/station; `9` fixed or runtime `[S]`).
- **Quad / Wake:** 3D body quad panels (`rankine` also couples these to a 2D Dawson free-surface panel patch; `hullwave` M7 takes 3D quad vortex-lattice foil panels and M6 also accepts triangulated hull surfaces; `prop_ad` wraps 3D cylindrical blade-0 quad VLM panels from radial schedules) and 3D lifting-wake strips (`hullwave` M7 uses an O(1)-memory circular-buffer trailing vortex-ring wake; `prop_ad` folds Z-fold cyclic steady helical trailing vortex wakes directly into the AIC).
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
| `hullwave` | ✓ | ✓ | ✓ | ✓ | ✓ | · | · |
| `hw_ad` | ✓ | · | ✓ | · | · | ✓ | ✓ |
| `prop_ad` | ✓ | · | · | · | · | · | ✓ |
| `urans` | ✓ | · | · | · | · | · | · |
| `les` | ✓ | · | · | · | · | · | · |
| `interfoam` | ✓ | · | · | · | · | · | · |
| `seakeep` | ✓ | ✓ | ✓ | ✓ | ✓ | · | · |
| `sk_ad` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

- **1DOF / 2DOF / Heel:** Sinkage (`g3`), coupled sinkage+trim (`g5/g6/m2`, `r5`, `wave_ib_equilibrium`, `hullwave` M3/M4/M6, `hw_ad` `hw_grad_steady_2dof_wave_drag_f64`), and parallel heel sweeps / roll stability (`g5/g6`, `hullwave` M8 calm large-angle GZ `0°–30°`, free-roll decay, and oblique `135°` coupled heave+roll+pitch). `rankine` `r5` is `◐` (converges most reliably at low-to-moderate `Fn ≈ 0.28–0.30`; falls back to `m2` at higher `Fn`).
- **6DOF:** `hullwave` (M3/M6/M7) solves 6-DOF coupled acceleration potential (`ψ = ψ0 + Σ a_j ψ_j`) with implicit hull + VLM foil added mass (`M + A_hull + A_foil`); `seakeep 6DOF` unlocks any subset via `dof_mask` + soft mooring; `sk_ad` does the same inside the differentiable rollout (`sk_evolve_two_level_6dof_{f64,f32}`, PRs #66 and #80). `hw_ad` supports both fixed 0-DOF and coupled 2-DOF free sinkage+trim `@grad` steady wave drag. `froude` is `◐` (matrix assembly kernels only).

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
| `hullwave` | ✓ | ✓ | ◐ | ✓ | ✓ | · | · | ✓ | ✓ | · |
| `hw_ad` | · | ✓ | ◐ | ✓ | ✓ | · | · | · | · | · |
| `prop_ad` | · | ✓ | · | ✓ | ✓ | · | · | · | · | · |
| `urans` | · | ✓ | · | ✓ | ✓ | ✓ | · | · | · | ✓ |
| `les` | · | ✓ | · | ✓ | ✓ | ✓ | · | · | · | ✓ |
| `interfoam` | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ | · | ✓ |
| `seakeep` | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ | ✓ | ◐ |
| `sk_ad` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · |

- **V=0 / Calm:** Zero-speed static/sloshing/roll-decay vs. calm-water forward speed (`V > 0`).
- **FS / Wake:** Free surface (`◐` = flat waterplane, linearized/Froude waves, or single-valued nonlinear σ-grid potential free surface in `hullwave`/`hw_ad` that cannot overturn or break; `✓` = full nonlinear 2-phase VOF) and lifting wakes/circulation (`✓` = explicit trailing Kutta strips, circular-buffer VLM vortex-ring wakes in `hullwave` M7, steady horseshoe VLM wakes in `hw_ad`, Z-fold cyclic helical trailing wakes in `prop_ad`, or viscous vorticity shedding; `rankine`/`wave_ib` have no lifting wakes).
- **Foil / 1-Ph / 2-Ph:** Hydrofoils & rotating blades (`rankine`, `wave_ib` `◐` = non-lifting only; `hullwave` M7 adds submerged lifting VLM foils coupled 2-way to the free surface and 6-DOF hull; `hw_ad` adds differentiable steady 3D VLM foil optimization with free-surface/rigid-lid images; `prop_ad` resolves Z-bladed open-water propellers with `@grad`); single-phase viscous vs. two-phase VOF.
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
| `hullwave` | ✓ | ✓ | ≈ | ≈ | ≈ | · | ✓ | ≈ | ≈ |
| `hw_ad` | · | ✓ | ≈ | ≈ | ≈ | · | · | · | · |
| `prop_ad` | · | · | · | ≈ | ≈ | · | · | · | · |
| `urans` | · | · | · | △ | △ | · | · | · | · |
| `les` | · | · | · | △ | △ | · | · | · | · |
| `interfoam` | · | · | · | ≈ | ≈ | ≈ | ✓ | · | · |
| `seakeep` | ✓ | ≈ | ≈ | · | ≈ | · | ✓ | ≈ | ≈ |
| `sk_ad` | ≈ | · | · | · | ≈ | · | · | △ | · |

### Notes Behind `≈`, `◐`, and `△` Entries
- **`hydro`:** Polygon-exact (`2.7e-16` vs. Scribanti), 8-vert sections lose ~2.8% on smooth hulls; `Sq/T` is `◐` because it balances static or externally prescribed loads only (light-draft `m2` & `g5`/`g6` bracketing hardened in PR #67).
- **`kochin` / `ad`:** `R_W` matches Michell to `0.38%` (thin hull) + cat `τ`, `2.5e-7` AD parity; `k5` Kelvin wake amplitude & phase fixed on `main`. Inviscid thin-ship theory only.
- **`froude`:** Exact `(B, C)` influence matrices & Jacobians (`7.4e-14` near-field), not forces.
- **`rankine`:** Dispersion matches Kelvin/Lamb (`0.15–3.4%`); in-kernel `r5` matches Series 64 sinkage (`+1.84%` vs `1.80% T` EFD) at `Fn=0.30`, but coupled `m2` shows `0.6–1.1°` trim error & wrong sinkage sign at `Fn ≥ 0.45` (`◐`). Bare potential `C_w` is `0.67–0.86×` EFD (`≈`), and `F_z` is non-lifting squat only (`◐`).
- **`wave_ib`:** Computes `R_W`, `R_p`, `F_z`, `M_y`, and 2-DOF trim with validation gates wired in PR #44 (`≈`, inviscid non-lifting, `nx ≤ 512`).
- **`hullwave`:** Nonlinear σ-grid potential flow from two-level SDF bricks (cut-cell PCG + 5-level GMG in M1–M4; fixed-K=48 ghost rows in M1), GPU waterline-clipped surface quadrature + degree-3 harmonic WLS + dry-transom ventilation BC & active-set Anderson (M6, PRs #131/#135), and potential-split VLM + circular-buffer wake for submerged lifting foils (M7, PR #139), all coupled live inside the Metal GPU 6-DOF RK4 solver (`MetalSurfaceCoupledSolver`). Direct steady M4 matches Kajitani (1983) Wigley within `11.4%` at `6/6` speeds free-trim (`40 mm`, `Fn=0.408 +0.5%`) and `5/6` captive. With M6 clipped-surface WLS + dry-transom BC, DTMB 5415 CAD gives `C_w = 1.13 / 3.18` vs `C_r ~ 1.32 / 3.75` (`-14% / -15%`), NPL 4b restores positive monotonic drag (`0.90→3.03` vs `C_r = 2.63–5.61`), and KCS Tokyo 2015 gives `C_w = 0.40 / 1.11` vs `~0.66 / 1.49` with monotonic free sinkage/trim (`-0.72→-1.03 cm` vs `-0.94→-1.70 cm`, trim `-0.21°→-0.37°` vs `-0.13°→-0.17°`, `≈`). M7 VLM foil lift matches thin-aerofoil (`0.42–0.73%`), 3D elliptic wing (`0.96%` lift / `4.56%` `C_Di`), Wagner (`0.09–2.48%`), Theodorsen (`0.33%` amp / `3.00°` phase), and Pass 2 wind-tunnel 3D wing/rudder EFD (NASA TP-3151 NACA 0015 spanwise `r = 0.992–0.995` / `C_L -8.8..-11.3%`; Molland & Turnock NACA 0020 rudder `4/4` `C_D0+C_Di` within `-4.3..+14.6%`, `C_L +7.9..+11.2%`; Ladson NACA 0012 slope `-5.6%`, PR #150) plus blade-resolved rotating 5-blade **PPTC VP1304** open-water VLM (`K_T -3.5%/+2.5%` at `J = 0.8/1.0`, `η_O` within `0.004–0.036` across `J = 0.40–1.46`, peak `0.724` vs `0.750` SVA EFD, PR #155), while live Metal GPU 6-DOF VLM coupling produces `19.48 mm` foil-only free-surface wake (`CL = 0.3286`, `A_33 = 71.25 kg`) and `+24.2 mm` dynamic Wigley foiling lift-off (`z: -7.92 -> +16.27 mm`, `Fz_foil = +61.2 N`, `100%` WLS; `≈`, inviscid only, no viscous stall). Coupled 6-DOF M3/M6/M8 tracks reference HullWave Wigley IV head-wave RAOs within `6–10%` (`0/34,352` unconverged PCG solves; M6 WLS improves mean sinkage to `-6.28 mm` vs `-7.2 mm`), matches **Journée (1992) Table 8-IV deep-water Model IV EFD** (`a2 = 0.2`, `V = 0.156 m³`, `h = 2.50 m`, `Fn = 0.20`) within **`1.3–5.9%`** across `5/6` wavelengths (`λ/L = 0.75, 1.25, 1.35, 1.50, 1.75`, `100%` WLS) with the 6-wavelength window-matched added-resistance sweep capturing the full `σ_aw(λ/L)` curve (`1.02` at `0.75`, peak `6.82` vs `6.60` at `1.00`, `4.85` vs `6.35` at `1.25`, `3.25` vs `3.60` at `1.35`, `1.93` vs `2.05` at `1.50`, `0.63` vs `-0.45` at `1.75`; spectral JONSWAP `R_aw = 0.671 N` vs `0.776 N` EFD, `-13.6%`), while the short-wave `λ/L = 1.00` flank (`+36.3%..+39.0%` heave / `+25.2%..+25.7%` pitch, grid-converged from `dx = 65 mm` to `50 mm` `225k` matching HullWave's inviscid `z/A = 0.85`) keeps `RAOs` at `≈`. M8 also validates calm large-angle GZ (`0.09%` `GM_T`, `0°–30°`), free-roll decay (`5.7%` `T_phi` + wave-radiation damping), oblique `135°` 3-DOF heave+roll+pitch (`0.000` head-sea roll symmetry), NPL 4b unsteady separated/dry-transom BC head-wave seakeeping (`Fn = 0.25`: wetted `-1.52 N` -> separated/dry `+0.71 N`, `100%` WLS), multi-component directional JONSWAP irregular seas (`hw_irreg_wave_target`, `hw1_cutcell_irreg_wave_rhs`: `32-comp` empty-tank `H_s = 99.2%` / `r = 0.992`, `24-comp` head-sea Wigley Model IV Welch spectral RAOs `+6.6%` heave / `+4.8%` pitch vs archived `journee_1992_wigley.json` Table 8-IV EFD with `coh = 0.992 / 0.946`, `H_{s,z} +9.8%`, `H_{s,θ} +0.3%`, `R_mean = +1.950 N`, `100%` WLS, plus short-crested `150°` `cos-2s` 3-DOF heave+roll+pitch), and **M7 VLM + M8 irregular tandem-foiling 6-DOF seakeeping** (`Test 8.9`: paired 24-comp head-sea JONSWAP gives `+18.1 mm` lift-off, `Fz_foil = +51.2 N`, `-82.8%` `H_{s,z}`, `-86.1%` `H_{s,θ}`; short-crested `150°` `s = 4` 3-DOF cuts `H_{s,φ}` `-95.1%` & `H_{s,θ}` `-59.2%`, `100%` WLS).
- **`hw_ad`:** Optimization-ready `@grad` steady nonlinear wave drag (`hullwave_grad.lay` for 0-DOF Laplace/steady + `hullwave_grad_2dof.lay` for coupled 2-DOF free sinkage+trim `hw_grad_steady_2dof_wave_drag_f64`, sharing `hullwave_grad_ops.lay`; in-kernel Anderson(m=8) + factored single-site BiCGSTAB IFT adjoint + direct 5-point 4-triangle fan smooth apertures `hwgFan4Open` + medial-axis-safe RMS face normals + C¹ outward waterline mask) and differentiable steady 3D single- & multi-surface VLM hydrofoil craft optimization (`hullwave_vlm_grad.lay`: `hw_vlm_grad_steady_forces_f64` for single wings + `hw_vlm_grad_multifoil_f64` for coupled main foil + aft stabilizer + surface-piercing strut/cant systems with full cross-induction AIC, exact analytical static pitch stability `dMy/dAlpha`, ITTC-57 + Hoerner + off-ideal bucket viscous drag `dragV`, depth-aware Brockett suction-peak cavitation penalty `cavPen`, and AP214 NURBS STEP / watertight binary STL CAD export via `scripts/export_hydrofoil_cad_and_verify.py`). Exhaustive G4 central FD matches across all 5 kernels (`4.11e-5` Laplace 1,578 coords, `9.69e-7` 0-DOF steady 679 coords, `7.03e-6` 2-DOF steady 680 coords, `6.64e-10`/`5.75e-7` single-foil VLM 37 coords, `1.63e-9`/`1.22e-6` multi-foil VLM 92 coords across all 3 image modes; analytical `dMy/dAlpha` matches FD to `9.01e-11`), Wigley `Fn=0.30` primal drag matches `hullwave_steady` within `+0.8..3.0%` at `50×40`/`40×30 mm` (`±0.5%` `eps_scale` stability, `4.3×` smaller lateral `cg.y` swing `[0.788, 1.014] N` with `6.7e-4 N` FTC accuracy), 2-DOF free sinkage/trim agrees within `0.15 mm` / `0.035°` on `62.5×50 mm`, 4-step constant-displacement `@grad` `SDFBrick` shape optimization cuts 2-DOF wave drag `-29.2%` (`0.912 -> 0.645 N`, confirmed `-31.8%` by `hullwave_steady`), single-foil VLM `@grad` cuts inverse-washout induced drag `-27.5%` (`e: 0.775 -> 1.065`) and free-surface `M_root` `-13.9%` (45 DOF), and 3-surface `35.0 kt` (`18.0 m/s`, seawater `σ = 0.596`) T-foil + stabilizer + strut `@grad` co-design cuts total drag `-22.7%` (`L/D: 12.39 -> 16.03`, `L -0.02%`) and `M_root` `-15.2%` while zeroing pitch trim (`My: -9,205 -> +0.1 N·m`), maintaining static stability (`dMy/dAlpha = +35,712 N·m/rad`), eliminating cavitation (`cavPen: 1.23e-2 -> 5.6e-8`), exporting 3 closed AP214 NURBS STEP solids (`chi = [2,2,2]`, `9.27e-13 mm` seam) & watertight STL (`5,518` tris), and verifying independently in unsteady M7 VLM (`L` within `0.13%`, `Di -16.5%`) and live Metal GPU 3D nonlinear free-surface flight (`Di -20.0%`, `My: -16.1 -> -0.1 N·m`).
- **`prop_ad`:** End-to-end `@grad` steady cyclic-symmetric marine propeller VLM (`lam_hullwave/prop_vlm_grad.lay`, PR #157) folding Z-blade copies and the attached zero-lag helical trailing vortex wake into a single `N_B × N_B` `Solver.luSolve` (exact algebraic cancellation of interior shed wake segments), with Hoerner/ITTC-57 profile drag (fixed physical thickness `t(r)`), Abbott–von Doenhoff off-ideal drag bucket `C_d = C_{d0} + 0.025(c_l - 4πf/c)^2`, and smooth sectional cavitation/stall cap `|c_l(r)| ≤ c_{l,max}`. On 5-blade **PPTC VP1304** (`8×4` panels/blade, 2-rev wake) at `J = 1.00`, primal hits `K_T = 0.3997` vs SVA Report 3752 EFD `0.4010` (`-0.3%`) and `10*K_Q = 1.0094` vs `0.9793` (`+3.1%`); `Lift`/`Drag` are `≈` (steady uniform open-water inflow, inviscid VLM + empirical section drag, no unsteady wake/cavitation bubbles). Constrained `@grad` optimization raises `η_O` `+3.14 pts` (`0.6116 -> 0.6431`) from a flat constant-pitch start at locked `K_T = 0.3997` (rediscovering Betz/Lerbs hub+tip pitch unloading & elliptic chord taper) and `+3.51 pts` (`0.6879 -> 0.7230`) on cruise re-optimization of VP1304 at `J = 1.20`; PRs #161/#163 export both designs to watertight 6-solid ISO 10303-21 AP214 NURBS STEP (`χ = 2`, seam `≤9.1e-14 mm`), binary STL, and SVA PFF 2.0 via `.lamp`-compiled `lam_hullwave/prop_cad.lay` (`0.15 ms` B-spline fit to `1.14e-13 mm`) & GPU `lam_sdf_brick/sdf_mesh_bake.lay` (`993 ms`, `36.2×` over Python), independently cross-checked in unmodified unsteady 5-blade M7 VLM (`Opt-B η_O = 0.7234` vs `VP1304 0.6772`, `+4.62 pts` at `J = 1.20`, matching cyclic `@grad` within `0.0004`).
- **`urans` / `les`:** `urans` uses exact `SA-noft2` + 3D vorticity + HRR; `les` nails 3D TGV energy decay (`0.0011–0.0017` RMSE vs. DNS) and tip-vortex roll-up / relative tandem downwash (`-29%` to `-33%`). **Both** are `△` on foil `Lift`/`Drag` because coarse `C = 22`-cell staircase bounce-back walls severely under-predict absolute `C_L` (`~0.10` LES / `~0.30` SA at `8°`). In the newer SDF + Spalding kernels, PR #149's passive `uTan1Target` slip cap eliminated the earlier 2× H105 negative/low drag (`LES C_D: -0.0229 -> +0.0225`, `L/D = 7.44`; `URANS C_D: +0.0028 -> +0.0414`, `L/D = 4.34`, passing strict gates with zero known failures), though hull/foil drag is not yet EFD-calibrated (`urans` submerged Wigley `40–91%` above the friction line).
- **`interfoam`:** Matches MARIN gauges `H4`/`H2` (`5.5–5.9 mm` / `13.9–15.0 mm` RMSE) and 25 ms-average `P1` slamming peak (`8.93` LES / `8.44` SA vs. `9.76 kPa`, i.e. `-8.5%` / `-13.6%`, so `Slam` is `≈` because the default SA model misses the 10% target; plateau `0.51–0.56 kPa`) with 8-level FV-scaled branch-free `V(2,2)` MG-PCG (`if4_prgh_poisson_pcg`, PR #162), coupled `if5_vof_vel_step`, and Spalding (1961) wall-law shear (exact Newton's 3rd law in `if6_two_phase_forces`). Also includes an SDF cut-cell + Spalding pipeline (`if0_sdf`–`if6_sdf`) with 8-level FV-scaled `V(2,2)` MG-PCG (`if4_sdf_prgh_poisson_pcg`, `5×–13×` faster on fine 2D/3D grids, `c=96` `576×4×480` `144+ → 9–10` iters / `498 ms`, 1.37M 3D `833:1` `46 → 7` iters / `504 ms`, exact Newton's 3rd law, PRs #154, #162), free-surface-blended bounded 3rd-order `QUICK`/LUST + 2nd-order TVD-MC advection shared by LES and SA, `-0.65·dx` active cutoff, pure-`phi` split-channel thin-foil `opX` transfer, and exact flush-wall contact (PRs #149, #154): Wigley `C_T ≈ 0.0053–0.0077` (Study C `2×` buoy `+0.29%`); Study D 2× H105+strut reaches `L/D = 2.64` (SA & LES; 1× `2.10`); HB-9 8 mm design drag drops `-23%` LES / `-34%` SA to `118.7 / 119.0 N` (vs OpenFOAM `69.5 N`, lift `+738 N` `+13.8%`, slope `525–528 N/deg`, sub-cell `z`-shift span tightened `3.4×–4.0×`); in `scripts/validate_viscous_hydrofoil.py` (`U1_urans_foil`), 2D NACA 0012 (`Re = 3e6`) cuts `0°` pressure drag `-53%` (`C_D = 0.0157` at `c = 48` → `0.0124` at `c = 96`, Spalding `C_f = 0.0073`; `+4°` `L/D = 17.2 → 24.4`), NACA 2412 hits `C_L = +0.239` at `0°` (`-0.3%` vs EFD `0.24`, meeting `≤ 3%`; `+0.249` at `c = 48`) and `L/D = 33.4` (`C_D = 0.0212`) at `+5°` (`c = 96`), 3D finite NACA 0012 wing `AR = 4` matches Helmbold (1942) within `+1.8%` (`≤ 3%` target; `AR = 6` `+6.0%`), and 2D two-phase submerged NACA 0012 (`h/c = 2.50 → 0.50`, `Fn_c = 3.0`) matches Parkin, Perry & Wu (1956) / Wadlin (1955) lift loss monotonically within `1.7%–9.9%` (`≤ 10%` target); MARIN `P1` `10.2` SA / `11.1` LES kPa, dependent on box position.
- **`seakeep 6DOF`:** Smooth cut-cells match hydrostatics (`C_44` `-1.9%`, `C_55` `-2.7%`, `F_z` `+2.0%`), free roll period (`T_n` `+1.9%`), and 4/4 irregular midship wave-height targets (`H_s` `95.7–96.6%` on the `3.20 m` 4-wall basin with `gamma = 1.0`, PR #141), with 8-level FV-scaled branch-free `V(2,2)` MG-PCG (`sk4_prgh_poisson_pcg`, PR #162) & coupled `sk5_vof_vel_step`. On deep-water **Journée (1992) Table 8-IV Wigley Model IV EFD** (`dx = 5 cm`, `Fn = 0.20`, PR #142), it meets `9/11` `S1` targets (`4/4` heave within `3.4%`, `3/3` added resistance `σ_aw` within `11.4%`, `2/4` pitch within `5.6%` with misses at `+12.8%`/`-11.8%`, calm drag `1.24×` EFD), and an inline Metal actuator-disk hook drives self-propelled **Tokyo 2015 JBC** (`1 - t = 0.820` vs `0.803` EFD, `+2.1%`, plus free-running 3-DOF in head waves, PR #155); `RAOs`, `R_W`, `Sq/T`, `Drag`, and `Drft` remain `≈` pending broader hull/heading EFD.
- **`sk_ad`:** Still water stays at rest (`<4e-4 N`), quadratic drag scaling (`U^1.98`), 4-level MG-PCG, hybrid hull+H105 foils & wave forcing, and exact `@grad` (`≤ 2.5e-8` vs. FD; native `f32` `@grad` kernels for Metal since PR #80, gradient cosine `0.9999999` vs. `F64`), but laminar only on coarse/medium grids (`≈`). With 6-DOF motion (PR #66), upright Wigley buoyancy is `7.1%` high and roll period `8.6%` long at `dx = 8 cm`; head-wave heave/pitch are `52%`/`56%` below in-repo STF at `dx = 22 cm` (`△`, smoke test only).

---

## 5. Validation Status

| Solver | Tow-Tank / Lab EFD | Analytic / DNS / Cross-Code | Key Benchmarks Checked |
|---|:---:|:---:|---|
| `hydro` | ◐ | ✓ | Static hull tables: Southampton NPL 10-model R71 (`Cb < 4%`), Athena 5365, DSYHS Sysser 01/16/19/20 (LCB `0.0–0.6 mm`, `30°` heel `dV ≤ 1.9e-16`), Series 60, ITTC S-175 (`0.07% Lpp` LCB), Fridsma A (`8-vtx` clips `2.2–4.5%`); exact Scribanti (`2.7e-16`), Wigley, `@grad` FD |
| `kochin` | ≈ | ✓ | Kajitani (1983) Wigley, Molland (1994) NPL 4b cat `τ` (`≤15%` EFD gate), Ratcliffe (2007) Athena (`-21%..-25%` `Fn≥0.53`, `0.8%` `Cw` at `Fn=0.62`), Series 60 & DSYHS 01/16 (`2–5×` wide-hull breakdown); exact Michell (`0.38%`), `k5` Kelvin Green's fn, `Chine` (`≤2%`) |
| `kochin_ad` | · | ✓ | Primal parity vs. `k4` & `Chine` (`3.5e-7`); `@grad` within `2.55e-7` of 64-bit central FD (`AD1`) |
| `froude` | · | ✓ | Exact Katz–Plotkin / Hess–Smith panel potential (`7.4e-14`), Wieselsberger duality (`A2`), `Dual2`/`@grad` FD |
| `rankine` | ≈ | ✓ | Kajitani Wigley (`0.67–0.86×`), Series 60 `Cb=0.60` SRI (`+2.5–2.6%` at `Fn=0.28–0.32`, `27 ms`), DSYHS 01 (`0.62–0.77×`), NPL 4b cat `τ` (`1.9–19%`), Athena, Series 64 (`r5` sink `2.2%` at `Fn=0.30`, `0.6–1.1°` trim gap `Fn≥0.45`); Kelvin/Lamb dispersion (`0.15–3.4%`) |
| `wave_ib` | ◐ | ≈ | EFD gates wired (`validate_wave_ib.py`: Kajitani, NPL 4b, Athena, Series 64) + PR #145/#150 **Glasgow SWATH 3** (`5/5` within `2.6–12.8%` `CT_S`) & **SWATH 1** (`4.03–4.33×` tandem hump amplification vs `4.27×` EFD), DSYHS 01 (`+8.3/+10.5/-5.9%` `Fn=0.35–0.45`), DSYHS 16 (`+0.8%`/`+8.4%`), Series 60 (`+8.8%` `Fn=0.35`), KCS (`Ct -13.7%`), DTC; Michell (`R_W` `20–38%` upwind damping) |
| `hullwave` | ◐ | ✓ | Kajitani Wigley (`40 mm` free-trim `6/6` within `11.4%`, 26-pt wave profiles `r=0.86–0.92`), JBC 18-pt wave profile (`r=0.886`), Series 60 2-DOF (`0.01–0.03°` trim; exposed `-0.8e-3` WLS stern bias on blunt closed sterns), Athena dry-transom (`Rt -9.9%/-11.6%`, `Fn=0.83` trim `0.03°`), DTMB 5415 (`Cw -14%/-15%`), NPL 4b (transom BC steady & unsteady), KCS (`Cw -40%/-25%`, squat/trim); M8 deep-water **Journée (1992) Table 8-IV EFD** (`5/6` RAOs `1.3–5.9%` across `λ/L=0.75..1.75`, 6-pt `σ_aw` sweep `6.82/4.85/3.25/1.93/0.63` vs `6.60/6.35/3.60/2.05/-0.45`, JONSWAP `R_aw -13.6%`, inviscid `+36%/+25%` at `1.00`), irregular JONSWAP seas (`32-comp` tank `H_s=99.2%`, `24-comp` Wigley IV spectral RAOs `+6.6%`/`+4.8%`, `H_{s,z} +9.8%`, `H_{s,θ} +0.3%`, short-crested `150°` 3-DOF), tandem-foiling irregular seas (`+18.1 mm` lift-off, `-82.8%` heave / `-86.1%` pitch / `-95.1%` roll), calm GZ (`0.09%`), roll decay (`5.7%`), oblique `135°`; M6 WLS (`2.35e-8`) & M7 VLM (`0.42–0.96%` analytic; Pass 2 wind-tunnel EFD: **NASA TP-3151 NACA 0015** spanwise `r=0.992–0.995` / `C_L -8.8..-11.3%`, **Molland & Turnock NACA 0020 rudder** `4/4` drag within `-4.3..+14.6%`, **Ladson NACA 0012** slope `-5.6%`; live Metal 6-DOF `+24.2 mm` lift-off) |
| `hw_ad` | · | ✓ | Exhaustive G4 `@grad` FD (`4.11e-5` Laplace 1,578 coords, `9.69e-7` 0-DOF steady 679 coords, `7.03e-6` 2-DOF steady 680 coords, `6.64e-10`/`5.75e-7` single-foil VLM 37 coords, `1.63e-9`/`1.22e-6` multi-foil VLM 92 coords across 3 image modes; `dMy/dAlpha` `9.01e-11` vs FD), 20.8k Wigley 0/2-DOF FD (`1.35e-8..1.3e-4`), exact d'Alembert (`-1e-6 N`), FTC waterline sweeps (`≤6.7e-4 N`), Wigley `50×40`/`40×30 mm` `+0.8..3.0%` vs `hullwave_steady`, 2-DOF sinkage/trim within `0.15 mm`/`0.035°`, constant-displacement 2-DOF `@grad` shape opt (`-29.2%`, confirmed `-31.8%`), single-foil VLM `@grad` elliptic wing (`1.48%`/`3.47%`), Prandtl twist opt (`-27.5%` `D_i`), & 45-DOF free-surface opt (`-13.9%` `M_root`), plus 3-surface `35 kt` T-foil + stabilizer + strut `@grad` co-design (`-22.7%` total drag, `-15.2%` `M_root`, `My -> +0.1 N·m`, `cavPen -99.999%`), AP214 NURBS STEP (`chi=[2,2,2]`, `9.27e-13 mm` seam) / watertight STL export, and independent unsteady M7 VLM (`0.13%` lift, `-16.5%` `D_i`) & live Metal GPU nonlinear free-surface (`-20.0%` `D_i`) cross-checks; no direct EFD sweep yet |
| `prop_ad` | ◐ | ✓ | 5-blade **PPTC VP1304** SVA Report 3752 EFD (`J = 1.00`: `K_T = 0.3997` vs `0.4010` `-0.3%`, `10*K_Q = 1.0094` vs `0.9793` `+3.1%`, `A_E/A_0 = 0.783`); VM/C99/Metal primal parity PASS, G4 exhaustive central-FD across 170 coords (`med_rel = 1.52e-9`, `max_rel = 3.02e-7`), 54-coord radial VP1304 FD (`1.95e-7`), Swift 6 Metal bindings (148 shaders), constrained `@grad` blade opt Benchmarks A (`+3.14 pts η_O` from scratch) & B (`+3.51 pts` cruise re-opt across `J = 0.6–1.4`, PR #157), plus ISO 10303-21 AP214 NURBS STEP/STL/PFF CAD export independently cross-checked in unsteady 5-blade M7 VLM (`+4.62 pts` at `J = 1.20`, matching cyclic `@grad` within `0.0004`, PR #161) |
| `urans` | · | ◐ | Exact `SA-noft2` properties (zero irrotational-strain production, `f_w`, C99/Metal parity); no tow-tank/wind-tunnel EFD or DNS force validation yet (`U1` pending) |
| `les` | · | ✓ | 256³-eq DNS 3D Taylor–Green Vortex (`Re=1600`, `0.0011–0.0017` KE RMSE) + SA/`Chine` tandem wake; no foil EFD yet |
| `interfoam` | ✓ | ✓ | **SPHERIC Test 2 / MARIN (Kleefsman 2005)** 1 kHz tank (`H4 5.5–5.9 mm`, `H2 13.9–15.0 mm`, `P1` 25 ms avg `8.93` LES / `8.44` SA vs `9.76 kPa`); **`U1_urans_foil` viscous hydrofoil suite** (`validate_viscous_hydrofoil.py`, PR #154): 2D NACA 0012/2412 (`Re=3e6`, `c=96`: `0012 0° C_Dp -53%`, `2412 0° C_L -0.3%`, `L/D=33.4`), 3D NACA 0012 wing vs Helmbold (`AR=4 +1.8%`, `AR=6 +6.0%`), 2D two-phase submerged foil (`h/c=2.5→0.5` within `9.9%` of Parkin–Perry–Wu/Wadlin), HB-9 8 mm drag `-23%/-34%` (`118.7/119.0 N`, lift `+13.8%` vs OF); PR #145/#150 towing-tank campaign: **KCS SA `-5.9%`**, **DARPA SUBOFF AFF-1** (`2.2–2.8×`) & **Glasgow SWATH 1/3**; Stokes wave energy (`97.7%` 3T w/ LES) |
| `seakeep` | ◐ | ≈ | **Journée (1992) Table 8-IV Wigley IV EFD** (`9/11` `S1` targets: `4/4` heave `≤3.4%`, `3/3` `σ_aw ≤11.4%`, `2/4` pitch), **KCS Case 2.10** (`4/12`), **ITTC S-175** (`2/6`), **Fridsma Model A planing** (`7/9` wave targets), **DTMB 5415 free roll decay** (`T_phi -0.1%` vs scaled IIHR wet EFD) & **SIMMAN 2008 static drift** (`β=10°`: exact signs, `MZ_b -5.5%` at `Fn=0.138`), **ONRT 5613** full-appendage brick, **DTMB Series 62** (`R/Δ -8.4%/+0.7%/+14.4%` at `Fn_nabla=1.68–2.50`, shallow caveat) & **USNA N15** stepped STL; analytic Wigley hydrostatics (`C_44 -1.9%`, `C_55 -2.7%`), `4/4` irregular JONSWAP `H_s` (`95.7–96.6%`), & STF RAOs (`7/8`) |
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
| `hullwave` | **`~0.25 s`** | Metal (`f32`/`df64`) | Direct steady nonlinear solve (`180k` nodes `40 mm`: `0.19–0.38 s`/speed cut-cell, `0.6–0.9 s` w/ M6 WLS; DTMB 5415 `3.7–4.3 s`; KCS `905k` `15.2–16.4 s`; `960` WLS queries `5.1–8.5 ms` Metal `df64`; M7 VLM 7-test suite `8.9 s` C99; M8 Surface+WLS coupled RK4 `~0.68–0.92 s`/step) |
| `hw_ad` | **`~2.8 s`** | 1c C99 (`F64`) | `20.8k`-cell Wigley `@grad` VJP (`0.71 s` primal / `2.80 s` VJP 0-DOF at tight tol; `0.46 s` 2-DOF primal; `8.8 ms` / `20.6 ms` 2-DOF on `252`-cell hull) |
| `prop_ad` | **`~52 ms`** | 1c C99 (`F64`) | 5-blade `8×4` PPTC VP1304 `@grad` VJP (`3.64 ms` primal / `52.0 ms` full 54-param `.vjp`, `14.3×` primal vs `108×` FD; full constrained blade opt `7.5 s`) |
| `urans` | **`~0.3 s`** | Metal (`f32`) | 1,800 steps (`7 C` flow-through, `221k` cells, `1,309 MLUPS`) |
| `les` | **`~0.5 s`** | Metal (`f32`) | 2,600-step time-averaged tandem foil wake (`332k` cells, `1,906 MLUPS`) |
| `interfoam` | **`~3.3 s`** | Metal (`f32`) | `1.11M` breaking hydrofoil (`480` st, `2,745 MDUPS`; `~6.4 s` `573k` MARIN `2k` st); 8-level FV MG-PCG (PR #162) runs `576×4×480` `1.11M` `c=96` Poisson in `498 ms` (`9 it`, `12.1×` faster) & `1.37M` 3D `833:1` in `504 ms` (`7 it`, `5.3×` faster) |
| `seakeep` | **`~46 s`** | Metal (`f32`) | Full 60 s irregular sea (`12k` st, `164k` 4-wall basin `45–47 s` GPU on 17-float TVD/5×5-aperture pipeline; `~3–4 s` regular) |
| `sk_ad` | **`~15 s`** | 1c C99 (`F64`) | 8-iter `@grad` 3D shape opt (`24×12×12`, `194 ms` primal / `0.78 s` VJP; `12.4 s` multi-threaded); 2-phase trim opt `24.2 s` (`21.3 s` multi-threaded) |
