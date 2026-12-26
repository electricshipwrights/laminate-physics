# Laminate Physics — `lam stats` Repository-Wide Performance Audit

This audit tracks `lam stats -corpus <file>.lay [-problems <file>.json]` across all **25 `.lay` corpora on `main`** (**238 kernels**, up from 16 corpora / 149 kernels at `282f604` after landing `lam_hullwave` Milestones 1–8, including M6 Surface+WLS/Transom CAD in `#131`/`#135`, M7 Potential-Split VLM in `#139`/`#146`, optimization-ready 0/2-DOF `hullwave_grad` in `#144`/`#151`, M8 irregular JONSWAP directional sea kernels in `hullwave_coupled.lay` in `#153`, `if4_sdf_prgh_poisson_pcg` in `#154`, and differentiable steady 3D VLM foil optimization in `hullwave_vlm_grad.lay`).

Baseline comparison:
- **Pre-campaign baseline**: `main @ 282f604` (original 15 fixture-verified corpora + `sdf_raymarch.lay`) and pre-optimization `lam_hullwave` M1–M7 (`#90`–`#124`, `#131`, `#139`).
- **Post-campaign state**: `main @ 20381a9` after **28 merged optimization, feature, docs, and cleanup PRs** (`#103`–`#112`, `#114`–`#118`, `#120`–`#121`, `#130`–`#139`, `#144`, `#146`; `#133` integrated via `#131`), all verified across VM/C99 (`-backend both`), emulated F32 (`-backend c-emu`), Apple Silicon Metal GPU (`-backend metal`), `@grad` VJP parity (`-backend c -grad`), and Swift 6 codegen.

---

## 1. Repository-Wide `lam stats` Ledger (`main @ 20381a9`)

### A. Original 16 Corpora (vs `main @ 282f604`)

| Corpus Module | Kernels | Methods | `L_compute` | `L_plumbing` | `L_static` | `W_dyn_total` (`282f604`) | `W_dyn_total` (`20381a9`) | Speedup (`Δ W_dyn`) | Key Delivered Wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [`lam_rankine/rankine.lay`](../lam_rankine/rankine.lay) | 5 | 151 | 3,309.0 | 254.1 | 3,563.1 | 2,387,717.5 | **368,458.1** | **`6.48×`** (`-84.6%`) | Hoisted `sdBBDirect`, 4-edge planar quad FS, 2-DOF Broyden (`r5`: `1.92M -> 207k`, `262 -> 19` max disp) |
| [`lam_sdf_foil/sdf_foil_test.lay`](../lam_sdf_foil/sdf_foil_test.lay) | 9 | 216 | 10,759.5 | 817.5 | 11,577.0 | 586,412.2 | **133,150.8** | **`4.40×`** (`-77.3%`) | Value-only hull lookup, uniform-section hoisting, F32 Newton tol `1e-6`, strip AABB pruning (`craft_sample_f64`: `158k -> 39k`) |
| [`lam_wave_ib/wave_ib.lay`](../lam_wave_ib/wave_ib.lay) | 4 | 86 | 3,723.0 | 338.7 | 4,061.7 | 350,200.0 | **112,917.6** | **`3.10×`** (`-67.8%`) | Tiered KS9 depth, inlined `vZmFs`, warm-start equilibrium, deduplicated FS coeffs (`forces_f64`: `125k -> 52k`) |
| [`lam_seakeeping/seakeeping.lay`](../lam_seakeeping/seakeeping.lay) | 19 | 481 | 29,669.0 | 2,530.7 | 32,199.7 | 152,490.1 | **112,593.2** | **`1.35×`** (`-26.2%`) | Single-dispatch `mgL0`, narrow-band `sk0`, `unzipToBuf` VOF fusion, `sk0_brick_hull` value-only, `6dof_f64`: `64.5k -> 19.7k` |
| [`lam_ad/kochin_ad.lay`](../lam_ad/kochin_ad.lay) | 6 | 122 | 4,244.5 | 473.4 | 4,717.9 | 117,877.9 | **65,612.9** | **`1.80×`** (`-44.3%`) | Bilinear trig factorization & deduplicated `panelPrep` (`ad2_mesh_vertex_grad`: `58.0k -> 26.5k`) |
| [`lam_interfoam/interfoam.lay`](../lam_interfoam/interfoam.lay) | 22 | 280 | 16,038.0 | 1,436.7 | 17,474.7 | 1,030,968.6 | **56,215.3** *(21k base)* | **`18.34×`** (`-94.5%`) | Narrow-band `if0` (`978k -> 38.0k`), `unzipToBuf` VOF fusion (`23 -> 13` disp), SDF 4-level MG-PCG (`if4_sdf_prgh_poisson_pcg`) & bounded QUICK/TVD-MC (`#154`) |
| [`lam_hydro/hydrostatics.lay`](../lam_hydro/hydrostatics.lay) | 8 | 135 | 3,638.5 | 350.7 | 3,989.2 | 606,209.1 | **43,800.4** | **`13.84×`** (`-92.8%`) | Precomputed heeled stations, exact `wpMoms`/secant `m2`, eliminated duplicate final `solveZwl` (`g5`/`g6`: `~280k -> 15.2k`) |
| [`stdlib/tests.lay`](../stdlib/tests.lay) | 20 | 286 | 6,729.0 | 527.7 | 7,256.7 | 51,466.7 | **40,440.6** | **`1.27×`** (`-21.4%`) | Chebyshev `lnPos`/`atan2Of`, reciprocal `Vec3./`/`Complex./`, early-exit Spalding (`std20`: `5.7k -> 2.8k`), rigid 6-DOF & wave opts |
| [`lam_kochin/kochin.lay`](../lam_kochin/kochin.lay) | 5 | 77 | 1,829.5 | 190.3 | 2,019.8 | 40,758.6 | **27,522.9** | **`1.48×`** (`-32.5%`) | Bilinear trig recurrence & hoisted panel weights |
| [`lam_froude/froude.lay`](../lam_froude/froude.lay) | 12 | 181 | 4,763.5 | 441.1 | 5,204.6 | 59,615.2 | **16,898.2** | **`3.53×`** (`-71.7%`) | Fast edge log/atan2 (`f5`: `25.3k -> 4.9k`), SSA-budget-clean VJP (`8/8 @grad` PASS) |
| [`lam_sdf_brick/sdf_brick_test.lay`](../lam_sdf_brick/sdf_brick_test.lay) | 9 | 104 | 5,810.5 | 465.5 | 6,276.0 | 12,245.2 | **10,114.7** | **`1.21×`** (`-17.4%`) | Unrolled 3×3×3 pullback & value-only two-level evaluation |
| [`lam_urans/urans.lay`](../lam_urans/urans.lay) | 10 | 173 | 6,560.0 | 567.5 | 7,127.6 | 20,227.0 | **7,168.9** | **`2.82×`** (`-64.6%`) | Guarded `if (isSponge)`, fused 18-link Bouzidi, early-exit Spalding (`u4_sdf`: `2,038 -> 1,071`; `u0`: `14.6k -> 3.9k`) |
| [`lam_les/les.lay`](../lam_les/les.lay) | 9 | 177 | 6,270.5 | 555.2 | 6,825.8 | 20,161.6 | **7,112.4** | **`2.83×`** (`-64.7%`) | `hrrCollideMoments`, `if (isSponge)`, fused Bouzidi + Spalding (`les4_sdf`: `1,968 -> 1,024`; `les0`: `14.6k -> 3.9k`) |
| [`lam_froude/froude_stage1.lay`](../lam_froude/froude_stage1.lay) | 6 | 118 | 2,666.0 | 235.3 | 2,901.3 | 10,711.9 | **5,939.2** | **`1.80×`** (`-44.6%`) | Far-field `rho >= 6.5` skip & shared quad vertex reuse (`bodyDual3NearPairs`: `4,451 -> 2,245`) |
| [`lam_vof/vof3d.lay`](../lam_vof/vof3d.lay) | 3 | 75 | 3,296.0 | 285.6 | 3,581.7 | 4,300.5 | **2,726.9** | **`1.58×`** (`-36.6%`) | East-only shift + `stdlib.vof.cicsamFaceFlux` (`vof1`: `845 -> 336`, `vof3`: `2,617 -> 2,085`, `19 -> 10` max disp) |
| [`lam_sdf_brick/sdf_raymarch.lay`](../lam_sdf_brick/sdf_raymarch.lay) | 3 | 182 | 10,726.0 | 858.9 | 11,584.9 | *(compile-only)* | *(compile-only)* | `8 -> 4` max disp | Bypassed unused slice/voxel buffers in `mode=0` & shared unrolled 3×3×3 helper (`L_static`: `11,926 -> 11,585`) |
| **Subtotal (Original 15 Fixture Corpora; +3 compile-only = 150)** | **147** | — | — | — | — | **5,451,362.1** | **1,010,671.9** | **`5.39×`** (`-81.5%`) | — |

### B. `lam_hullwave` Corpora (Milestones 1–7 on `main`)

| Corpus Module | Kernels | Methods | `L_compute` | `L_plumbing` | `L_static` | Pre-Opt `W_dyn` | Current `W_dyn` | Speedup (`Δ W_dyn`) | Key Delivered Wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [`lam_hullwave/hullwave_grad_2dof.lay`](../lam_hullwave/hullwave_grad_2dof.lay) | 4 | 109 | 10,199.0 | 965.9 | 11,164.9 | 236,892.0 | **188,065.0** | **`1.26×`** (`-20.6%`) | Factored single-site BiCGSTAB IFT adjoint, analytical `@grad hwgComputeFan4Faces`, batched 5-pt brick bwd, 8-iter fill bwd, parallel CI split (`~4×` faster `.vjp` compile, `1,421 -> 653` max disp) |
| [`lam_hullwave/hullwave_vlm.lay`](../lam_hullwave/hullwave_vlm.lay) | 18 | 87 | 3,315.0 | 296.4 | 3,611.4 | 283,897.0 | **173,936.8** | **`1.63×`** (`-38.7%`) | Shared-edge Biot–Savart dedup, Law-of-Cosines `dotTerm2`, unit-AIC scalar dot, mirror `(dx,dy,h)` reuse, guarded fused `atan2`, midpoint reuse (`#146`) |
| [`lam_hullwave/hullwave_surface.lay`](../lam_hullwave/hullwave_surface.lay) | 20 | 61 | 7,084.0 | 554.7 | 7,638.7 | 4,496,645.9 | **172,019.3** | **`26.14×`** (`-96.2%`) | Single-dispatch 83-moment Crout `LDL^T` WLS + fused waterline clipping + dry-transom BC (`#131`, `#133`, `#135`) |
| [`lam_hullwave/hullwave_grad.lay`](../lam_hullwave/hullwave_grad.lay) | 5 | 111 | 9,396.5 | 915.4 | 10,311.9 | 199,634.0 *(2k)* | **155,366.8** *(2k)* | **`1.28×`** (`-22.2%`) | Saturation fast-path `hwgFan4Open` + analytical `@grad hwgComputeFan4Faces`, zero redundant primal solve, factored single-site IFT adjoint (`3.5×` faster `.vjp` compile, `1,311 -> 640` max disp) |
| [`lam_hullwave/hullwave_vlm_grad.lay`](../lam_hullwave/hullwave_vlm_grad.lay) | 2 | 36 | 1,322.5 | 111.6 | 1,434.1 | 111,818.3 *(1k)* | **111,711.8** *(2k)* | **`1.60×`** *(+multi-foil)* | End-to-end `@grad` single- (`69.9k`) & multi-surface (`41.8k`) steady 3D VLM foil + stabilizer + strut craft co-design; hoisted `O(NB)` prep, shared vertex `(r, s, invR)`, flattened `[NE]` unique edges, `O(NSTR)` viscous/cavitation hoisting (`0.4 ms` VJP) |
| [`lam_hullwave/hullwave.lay`](../lam_hullwave/hullwave.lay) | 14 | 113 | 13,028.0 | 952.6 | 13,980.6 | 76,014.0 | **43,748.2** | **`1.74×`** (`-42.4%`) | `actSign` zero-div MG + `shift3d` smoothers/residual (`hw1/hw2` solves `-17%..-22%`, `1.55×` less VM CPU; CI `Primal checks` `10m57s -> 3m54s`) |
| [`lam_hullwave/hullwave_rk4.lay`](../lam_hullwave/hullwave_rk4.lay) | 8 | 61 | 5,212.0 | 410.2 | 5,622.2 | 12,487.0 | **5,050.5** | **`2.47×`** (`-59.6%`) | Fused RK4 / waterplane fill passes & hoisted invariants |
| [`lam_hullwave/hullwave_steady.lay`](../lam_hullwave/hullwave_steady.lay) | 6 | 29 | 1,485.0 | 111.9 | 1,596.9 | 9,340.0 | **3,524.1** | **`2.65×`** (`-62.3%`) | Optimized Kelvin preconditioner & 2D sweeps |
| [`lam_hullwave/hullwave_coupled.lay`](../lam_hullwave/hullwave_coupled.lay) | 12 | 32 | 3,673.0 | 259.9 | 3,932.9 | 2,320.0 *(8k)* | **1,899.4** *(12k)* | `1.22×` *(+4 irreg k)* | Fused coupled `psi0` RHS + runtime-sized `NW`-component irregular wave target & RHS (`hw_irreg_wave_target`, `hw1_cutcell_irreg_wave_rhs`) |
| **Subtotal (`lam_hullwave` M1–M8 + VLM `@grad`)** | **88** | — | — | — | — | **5,429,048.2** | **813,477.6** | **`6.67×`** (`-85.0%`) | *(pre-opt reflects post-`#144` 0/2-DOF split `199.6k + 236.9k`; `#151` cut `436.5k -> 343.4k`, `-21.3%`; VLM `-38.7%` in `#146`; VLM `@grad` `-37.5%`; +4 irreg-wave kernels)* |
| **Grand Total (All 24 Fixture Corpora + Raymarcher = 25 Corpora)** | **238** | — | — | — | — | **10,880,410.3** | **1,824,149.5** | **`5.96×`** (`-83.2%`) | — |

---

## 2. Completed Optimization, Feature & Cleanup PRs (`#103`–`#151`)

| PR | Branch | Scope | Verified Result |
|---|---|---|---|
| `#103` | `perf/if0-sdf-narrowband` | `lam_interfoam/interfoam.lay`, `stdlib/sdf_foil.lam` | Narrow-band `if0` + exact filled-section/Bézier bounds (`if0_craft`: `978k -> 38k`, `99 -> 5` disp) |
| `#104` | `perf/rankine-opt-v2` | `lam_rankine/rankine.lay` | Hoisted `sdBBDirect`, 4-edge planar quad FS, 2-DOF Broyden (`2.39M -> 368k`, **`6.48×`**) |
| `#105` | `perf/vof-axis-fusion` | `stdlib/vof.lay`, `lam_interfoam`, `lam_seakeeping` | `.unzipToBuf` 3-axis fusion (`vof_vel_step` `23 -> 13` disp, `1a/1b` `5 -> 3` disp) |
| `#106` | `perf/wave-ib-opt-v2` | `lam_wave_ib/wave_ib.lay` | Tiered KS9 depth, inlined `vZmFs`, warm-start equilibrium (`350k -> 113k`, **`3.10×`**) |
| `#107` | `perf/cutcell-mg-pcg` | `stdlib/cutcell.lay`, `lam_interfoam`, `lam_seakeeping` | Single-dispatch `mgL0` matvec, guarded closed-domain pin, `cAlphaSmooth == 0` fast-path |
| `#108` | `perf/lbm-spalding-opt` | `stdlib/turbulence.lam`, `stdlib/lbm.lam`, `lam_les`, `lam_urans` | `hrrCollideMoments`, `if (isSponge)`, fused 18-link Bouzidi, early-exit Spalding (`~2.8×`) |
| `#109` | `perf/hydro-opt-v2` | `lam_hydro/hydrostatics.{lam,lay}` | Hoisted heeled stations, exact `wpMoms`/secant `m2`, deduplicated final `solveZwl` (`13.84×`) |
| `#110` | `perf/sdf-foil-v2` | `stdlib/sdf_foil.{lam,lay}` | Value-only hull lookup, uniform-section hoisting, F32 Newton tol `1e-6` (`4.40×`) |
| `#111` | `perf/seakeeping-brick-and-raymarch` | `lam_seakeeping`, `lam_sdf_brick/sdf_raymarch.lay` | `sk0_sdf_brick_hull` value-only + raymarcher `mode=0` buffer bypass (`8 -> 4` max disp) |
| `#112` | `perf/interfoam-stencils` | `lam_interfoam/interfoam.{lam,lay}` | Fused stencils, dead-branch pruning & compact neighbor views |
| `#114` | `perf/sdf-brick-v2` | `stdlib/sdf_brick.{lam,lay}` | Unrolled 3×3×3 stencil contraction & value-only pullback |
| `#115` | `perf/kochin-ad-and-froude` | `lam_kochin`, `lam_ad`, `lam_froude` | Bilinear trig recurrence, deduplicated `panelPrep`, fast F32 edge log/atan2 (`1.5×–3.5×`) |
| `#116` | `perf/vof3d-and-stdlib` | `lam_vof/vof3d`, `stdlib/core.lam`, `stdlib/vec.lam` | East-only VOF shift, reciprocal `Vec3./`/`Complex./`, 0-sqrt Chebyshev `lnPos`/`atan2Of` |
| `#117` | `perf/seakeeping-stencils` | `lam_seakeeping/seakeeping.{lam,lay}` | Hoisted wave/stencil views & active-cell guards |
| `#118` | `perf/sk0-sdf-narrowband` | `lam_seakeeping/seakeeping.lay` | Narrow-band two-level hull/craft initialization (`sk0`) |
| `#120` | `perf/lbm-sdf-geom` | `lam_urans/urans.lay`, `lam_les/les.lay` | Narrow-band SDF geometry initialization (`u0`/`les0`: `14.6k -> 3.9k`) |
| `#121` | `perf/waves-and-rigid6dof` | `stdlib/waves.lam`, `stdlib/rigid6dof.lam` | Hoisted wave kinematics & compact 6-DOF integration |
| `#130` | `perf/hullwave-m1-m4-opt` | `lam_hullwave/hullwave{,_rk4,_coupled,_steady}.lay` | `actSign` zero-div MG, fused RK4/steady/coupled passes (`1.6×–2.7×`) |
| `#131` | `feat/hullwave-surface-wls` | `lam_hullwave/hullwave_surface.lay` | Merged Milestone 6 waterline-clipped surface quadrature + degree-3 harmonic WLS (`#133` integrated, `171.9k` `W_dyn`) |
| `#132` | `perf/hullwave-grad-opt` | `lam_hullwave/hullwave_grad.lay` | GMG & adjoint optimizations (`314k -> 153k`) |
| `#133` | `perf/hullwave-surface-opt` *(merged via `#131`)* | `lam_hullwave/hullwave_surface.lay` | Single-dispatch 83-moment Crout `LDL^T` WLS + fused clipping (`4.50M -> 172k`, **`26.14×`**) |
| `#134` | `fix/froude-grad-ssa-budget` | `lam_froude/froude.lay`, `lam_hullwave/hullwave_grad.lay` | Deduplicated Froude VJP fallbacks (SSA budget `< 65,536`) + `shift3d` L0 sweeps (`4.11×` faster VM, `148k` `W_dyn`) |
| `#135` | `feat/hullwave-transom-cad` | `lam_hullwave/hullwave_surface.lay`, `scripts/validate_hullwave_surface.py` | Dry-transom active-set BC (Doctors) + DTMB 5415, NPL 4b, & KCS CAD validation (`172.0k` `W_dyn`) |
| `#136` | `perf/hullwave-shift3d-mg` | `lam_hullwave/hullwave.lay` | `shift3d` GMG smoothers & residual (`48.7k -> 43.7k`, `1.55×` less VM CPU, CI `Primal checks` `3m54s`) |
| `#137` | `chore/post-merge-dedup` | `lam_seakeeping/seakeeping.lam`, `lam_interfoam/interfoam.lam` | Deduplicated Spalding wall law onto `stdlib.turbulence.spaldingWallLaw` & removed 16 dead helpers (`-203` net lines) |
| `#138` | `docs/performance-audit-update` | `docs/performance_audit.md` | Post-campaign `lam stats` audit ledger across 21 corpora (`d0ceb17`) |
| `#139` | `feat/hullwave-vlm-m7` | `lam_hullwave/hullwave_vlm.lay`, `scripts/validate_hullwave_vlm.py` | Milestone 7 potential-split VLM + 1-disp `O(1)` circular-buffer wake (`18` kernels, `L_static = 2,691`, `W_dyn = 283.9k`) |
| `#144` | `fix/hullwave-grad-primal` | `lam_hullwave/hullwave_grad.lay`, `lam_hullwave/BUILD.bazel`, `scripts/validate_hullwave_grad.py` | Direct 5-pt `hwgFan4Open` + RMS normals (`+0.8–3.0%` vs `hullwave_steady`, `4.3×` less lateral swing) + coupled 2-DOF free-trim `@grad` (`-29.2%` shape opt, confirmed `-31.8%`) + 6 parallel prebuilt Bazel C99 runners |
| `#146` | `perf/hullwave-vlm-opt` | `lam_hullwave/hullwave_vlm.lay` | Shared-edge Biot–Savart dedup, Law-of-Cosines `dotTerm2`, unit-AIC scalar dot, mirror reuse, guarded fused `atan2`, & midpoint reuse (`283.9k -> 173.9k`, **`1.63×`**, `-38.7%`, `hw_vlm_forces` `-48.1%`) |
| `#151` | `perf/hullwave-grad-ci-and-opt` | `lam_hullwave/hullwave_grad{,_2dof,_ops}.lay`, `.github/workflows/ci.yml` | Factored single-site BiCGSTAB IFT adjoint, analytical `@grad` `hwgComputeFan4Faces`/`hwgSampleTwoLevelBrickPhi5`/`hwgFillFromMaskShift3D`, zero redundant primal solve, and parallel 0/2-DOF `@grad` CI split (`436.5k -> 343.4k`, **`1.27×`**, `-21.3%`; `.vjp` compile `3.5×–4×` faster, `max_dispatches` `>51%` lower) |

---

## 3. Remaining Structural Follow-Ups (Post-Campaign Backlog)

All original P0/P1/P2 audit items are complete; remaining opportunities are structural/architectural rather than low-hanging kernel waste:

1. **`lam_rankine/rankine.lay` (`W_dyn = 368.5k`, `#1` remaining single corpus)**: Dominated by dense `M × M` BEM assembly and direct `Solver.luSolve` in `r5_rankine_equilibrium` (`207k`, `19` max disp) and `r4_rankine_fs_loads` (`89k`, `22` max disp). Further large gains require multipole/FMM or iterative GMRES+block-Jacobi rather than local panel arithmetic.
2. **`lam_hullwave/hullwave_grad{,_2dof}.lay` (`W_dyn = 343.4k` combined: `155.4k` 0-DOF + `188.1k` 2-DOF, down `-21.3%` from `436.5k`)**: Factored single-site BiCGSTAB IFT adjoints, analytical `@grad hwgComputeFan4Faces`, batched 5-pt brick pullback, 8-iter fill pullback, and the 0-DOF/2-DOF parallel corpus split cut `.vjp` C99 compile times `3.5×–4×` and max dispatches `>50%`. Remaining primal `W_dyn` is dominated by the 5 direct `SDFBrick` face/corner lookups and multi-level GMG sweeps inside each Anderson step.
3. **`lam_hullwave/hullwave_vlm.lay` (`W_dyn = 173.9k`, `#3` remaining)**: Reduced `1.63×` (`-38.7%`) in `#146` via shared-edge deduplication and precomputed edge/AIC geometry (`hw_vlm_forces` `78.1k -> 40.6k`, `hw_vlm_solve_gamma` `32.6k -> 20.6k`). Further large gains on very large foil+wake lattices would require far-field multipole clustering or Barnes–Hut treecode rather than local segment arithmetic.
4. **`lam_hullwave/hullwave_surface.lay` (`W_dyn = 172.0k`, `#4` remaining)**: Dominated by `hw_wls_eval_{f32,f64}` (`84.6k` / `84.9k`), already reduced `26.14×` via single-dispatch 83-moment Crout `LDL^T`; further gains would require lower-degree WLS or caching basis moments across fixed-pose solves.
5. **`lam_seakeeping/seakeeping.lay` (`L_static = 32.2k`, `#1` static size)**: Still bundles 19 kernels (packed F32 `sk0..sk6` + differentiable F64/F32 FSI & 6-DOF) in one compilation unit; splitting forward packed vs differentiable cut-cell corpora would reduce compile time and Metal shader binary size without changing `W_dyn`.
6. **Compiler-level `shift3d` vs `(0 until N).map` rule of thumb**: In both `hullwave_grad.lay` (`#134`) and `hullwave.lay` (`#136`), replacing `(0 until N).map { idx => z(idx ± stride) }` with `shift3d(..., Halo.Zero)` delivered **`1.55×–4.11×` faster Go VM execution** (and coalesced GPU stencil loads) alongside lower `W_dyn`. New 3D stencil kernels should default to `shift3d` rather than manual index arithmetic.
