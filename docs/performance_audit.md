# Laminate Physics — `lam stats` Repository-Wide Performance Audit

This audit tracks `lam stats -strict-perf -corpus <file>.lay [-problems <file>.json]` across all **30 `.lay` corpora on `main`** (**266 kernels**: 29 fixture-verified corpora with per-problem `max_dispatches` & `max_w_dyn` budgets plus `sdf_raymarch.lay`), enforcing **zero `[PERF_*]` static warnings across 100% of corpora in Bazel CI** (`_STRICT_PERF_EXEMPT_CORPORA = frozenset()`).

Campaign milestones:
- **Pre-campaign baseline (`main @ 282f604` + initial `lam_hullwave` M1–M7)**: `10,880,410.3` `W_dyn_total` across the original 24 fixture corpora (`238` kernels across 25 corpora).
- **Wave 1 — Kernel & algorithmic optimization campaign (`main @ 20381a9`, PRs `#103`–`#151`)**: Reduced the matched 24 fixture corpora to `1,865,993.8` `W_dyn_total` (`1,824,149.5` excluding `hullwave_vlm_grad`'s second multi-foil kernel; `5.83×` / `-82.8%`).
- **Wave 2 — Language constructs, static performance lints, lazy dominator load-sinking & repo-wide `-strict-perf` enforcement (`main @ 9fa6c0c`, `lam @ 9ec4357`, `laminate` PRs `#54`–`#59`, `#62`, `#66`, `#67` + `laminate-physics` PRs `#165`, `#167`–`#171`, `#179`, `#187`, `#189`–`#192`)**:
  - Added first-class `.stencil6(dims, halo)`, `.toBufs` (2..8 fused multi-output maps), `@grad(remat)` (checkpointed stage rematerialization), `Solver.loop(s, K)`, `Solver.krylovLinearSolve` (custom-VJP implicit linear adjoint), `Solver.broyden2x2`, 6 static `[PERF_*]` lints (`PERF_MANUAL_STENCIL_GATHER`, `PERF_SIBLING_MAP_FUSION`, `PERF_INVARIANT_LOOP_STAGE`, `PERF_UNFUSED_MULTIOUT`, `PERF_AD_REMAT_CANDIDATE`, `PERF_F32_SUB_ULP_TOL`), `lam check`/`lam stats -strict-perf`, per-problem `max_dispatches` & `max_w_dyn` CI regression gates, and lowest-common-dominator (LCA) lazy `View`/`Stencil6`/`shift3d` load-sinking with 3D coordinate CSE and boundary-safe `Halo.Zero`.
  - Cut the matched 24 fixture corpora by an **additional `-15.4%`** (`1,865,993.8 -> 1,579,470.3`, **`6.89×` cumulative speedup / `-85.5%`** vs pre-campaign), cut **`-5,839` generated Metal shader lines** across the 9 checked-in `.metal` snapshots vs PR `#165` (`72,690 -> 66,851`), cut Revolve-16 seakeeping VJP C99 codegen **`-70.3%`** (`~667k -> 197,984` lines), and delivered up to **`1.99×` faster live Apple Silicon Metal GPU** and **`2.97×` faster C99** kernel execution on `64³` (`262,144`-cell) 3D grids.

---

## 1. Repository-Wide `lam stats -strict-perf` Ledger (All 30 Corpora, `lam @ 9ec4357`)

### A. Original 16 Corpora (vs `main @ 282f604` and `main @ 20381a9`)

| Corpus Module | Kernels | Methods | `L_compute` | `L_plumbing` | `L_static` | `W_dyn_total` (`282f604`) | `W_dyn_total` (`20381a9`) | `W_dyn_total` (`9ec4357`) | Speedup vs `282f604` (`vs 20381a9`) | Key Delivered Wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [`lam_rankine/rankine.lay`](../lam_rankine/rankine.lay) | 5 | 144 | 2,646.0 | 239.9 | 2,885.9 | 2,387,717.5 | 368,458.1 | **261,965.2** | **`9.11×`** (`-28.9%`) | `Solver.krylovLinearSolve` + `Solver.broyden2x2` + `.toBufs` (`#169`), hoisted `sdBBDirect`, 4-edge planar quad FS |
| [`lam_sdf_foil/sdf_foil_test.lay`](../lam_sdf_foil/sdf_foil_test.lay) | 9 | 222 | 10,509.5 | 801.6 | 11,311.1 | 586,412.2 | 133,150.8 | **118,664.2** | **`4.94×`** (`-10.9%`) | Value-only hull lookup, uniform-section hoisting, F32 Newton tol `1e-6`, `Solver.loop` & `.toBufs` (`#171`) |
| [`lam_seakeeping/seakeeping.lay`](../lam_seakeeping/seakeeping.lay) | 20 | 506 | 30,365.5 | 2,610.3 | 32,975.8 | 152,490.1 | 112,593.2 | **103,339.1** | **`1.48×`** (`-8.2%`, +1k) | `.stencil6`, `.toBufs` (`-12/-13` evolve disp), `@grad(remat)` (`-70.3%` Revolve-16 VJP C99 lines `667k -> 198k`), LCA load-sinking (`-3,060` MSL lines, `#191`) |
| [`lam_wave_ib/wave_ib.lay`](../lam_wave_ib/wave_ib.lay) | 4 | 83 | 3,153.0 | 296.9 | 3,449.9 | 350,200.0 | 112,917.6 | **69,512.0** | **`5.04×`** (`-38.4%`) | `Solver.krylovLinearSolve` + `Solver.broyden2x2` + `.toBufs` (`#169`), tiered KS9 depth, warm-start equilibrium |
| [`lam_ad/kochin_ad.lay`](../lam_ad/kochin_ad.lay) | 6 | 122 | 4,236.0 | 473.3 | 4,709.3 | 117,877.9 | 65,612.9 | **65,421.7** | **`1.80×`** (`-0.3%`) | Bilinear trig factorization, deduplicated `panelPrep`, `.toBufs` & budgets (`#171`) |
| [`lam_interfoam/interfoam.lay`](../lam_interfoam/interfoam.lay) | 24 | 282 | 16,703.0 | 1,500.4 | 18,203.4 | 1,030,968.6 | 56,215.3 *(22k)* | **56,487.4** *(24k)* | **`18.25×`** (+2 new k) | `.stencil6`, `.toBufs`, `Solver.loop` (`274 -> 0` `PERF_*`, `if0_sdf_*` `34 -> 12` static disp, `if4_*_mg` `134 -> 37`, `-1,584` MSL lines, `#189`) |
| [`lam_hydro/hydrostatics.lay`](../lam_hydro/hydrostatics.lay) | 8 | 135 | 3,594.5 | 347.3 | 3,941.8 | 606,209.1 | 43,800.4 | **41,921.5** | **`14.46×`** (`-4.3%`) | Hoisted heeled stations, exact `wpMoms`/secant `m2`, `Solver.loop` & `.toBufs` (`#171`) |
| [`stdlib/tests.lay`](../stdlib/tests.lay) | 21 | 293 | 7,283.5 | 597.2 | 7,880.7 | 51,466.7 | 40,440.6 *(20k)* | **35,755.5** *(21k)* | **`1.44×`** (`-11.6%`, +1k) | `stdlib/cutcell.lay` `.stencil6` + `.toBufs` (`std18` `14 -> 7` disp, `std21` static `131 -> 34`, `#189`), Chebyshev `lnPos`/`atan2Of`, early-exit Spalding |
| [`lam_kochin/kochin.lay`](../lam_kochin/kochin.lay) | 5 | 77 | 1,817.5 | 190.5 | 2,008.0 | 40,758.6 | 27,522.9 | **27,471.8** | **`1.48×`** (`-0.2%`) | Bilinear trig recurrence, hoisted panel weights & budgets (`#171`) |
| [`lam_froude/froude.lay`](../lam_froude/froude.lay) | 12 | 161 | 4,520.0 | 434.1 | 4,954.1 | 59,615.2 | 16,898.2 | **13,714.9** | **`4.35×`** (`-18.8%`) | Fast edge log/atan2, `.toBufs` sibling fusion & SSA-clean VJP (`#134`, `#171`) |
| [`lam_sdf_brick/sdf_brick_test.lay`](../lam_sdf_brick/sdf_brick_test.lay) | 9 | 108 | 5,882.5 | 480.7 | 6,363.2 | 12,245.2 | 10,114.7 | **9,446.4** | **`1.30×`** (`-6.6%`) | `.stencil6`/`.toBufs`, unrolled 3×3×3 pullback & value-only two-level evaluation (`#171`) |
| [`lam_urans/urans.lay`](../lam_urans/urans.lay) | 10 | 160 | 5,987.0 | 528.7 | 6,515.7 | 20,227.0 | 7,168.9 | **6,432.5** | **`3.14×`** (`-10.3%`) | `.stencil6` + LCA dominator `stateGrid` `92 B -> 4 B` interior load-sinking (`1.10×` Metal GPU, `1.72×` C99 at `64³`, `-20.6%` MSL lines, `#167`, `#192`) |
| [`lam_les/les.lay`](../lam_les/les.lay) | 9 | 167 | 5,739.0 | 521.0 | 6,260.0 | 20,161.6 | 7,112.4 | **6,350.5** | **`3.17×`** (`-10.7%`) | `.stencil6` + LCA dominator `stateGrid` `92 B -> 4 B` interior load-sinking (`1.07×` Metal GPU, `2.18×` C99 at `64³`, `-23.2%` MSL lines, `#167`, `#192`) |
| [`lam_froude/froude_stage1.lay`](../lam_froude/froude_stage1.lay) | 6 | 126 | 3,280.0 | 298.7 | 3,578.7 | 10,711.9 | 5,939.2 | **5,066.1** | **`2.11×`** (`-14.7%`) | Far-field `rho >= 6.5` skip, shared quad vertex reuse & `.toBufs` (`#171`) |
| [`lam_vof/vof3d.lay`](../lam_vof/vof3d.lay) | 3 | 63 | 2,815.5 | 243.4 | 3,058.9 | 4,300.5 | 2,726.9 | **2,593.4** | **`1.66×`** (`-4.9%`) | `.stencil6`, East-only shift + `stdlib.vof.cicsamFaceFlux`, LCA load-sinking (`-17.9%` MSL lines vs `74ff23a`, `#167`) |
| [`lam_sdf_brick/sdf_raymarch.lay`](../lam_sdf_brick/sdf_raymarch.lay) | 3 | 194 | 10,890.5 | 893.9 | 11,784.4 | *(compile-only)* | *(compile-only)* | *(compile-only)* | `8 -> 4` max disp | `mode=0` buffer bypass, shared 3×3×3 helper, `lam stats -strict-perf` clean (`#111`, `#171`) |
| **Subtotal (Original 15 Fixture Corpora + Raymarcher = 16)** | **154** | — | **119,423.0** | **10,457.9** | **129,880.9** | **5,451,362.1** | **1,010,671.9** | **824,142.1** | **`6.61×`** (`-18.5%` vs `20381a9`) | — |

### B. Matched 9 `lam_hullwave` M1–M8 Corpora

| Corpus Module | Kernels | Methods | `L_compute` | `L_plumbing` | `L_static` | Pre-Opt `W_dyn` | `W_dyn` (`20381a9`) | `W_dyn` (`9ec4357`) | Speedup vs Pre-Opt (`vs 20381a9`) | Key Delivered Wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [`lam_hullwave/hullwave_grad_2dof.lay`](../lam_hullwave/hullwave_grad_2dof.lay) | 4 | 116 | 9,179.0 | 919.9 | 10,098.9 | 236,892.0 | 188,065.0 | **165,348.8** | **`1.43×`** (`-12.1%`) | `Solver.krylovLinearSolve`, `.stencil6`, `.toBufs`, `@grad(remat)` (`-240+` dynamic dispatches, `-3+ MB` DRAM, `#168`) |
| [`lam_hullwave/hullwave_vlm.lay`](../lam_hullwave/hullwave_vlm.lay) | 18 | 86 | 2,944.0 | 293.7 | 3,237.7 | 283,897.0 | 173,936.8 | **156,227.7** | **`1.82×`** (`-10.2%`) | Shared-edge Biot–Savart dedup, `.toBufs` sibling fusion & loop hoisting (`#146`, `#170`) |
| [`lam_hullwave/hullwave_surface.lay`](../lam_hullwave/hullwave_surface.lay) | 20 | 62 | 7,461.0 | 610.0 | 8,071.0 | 4,496,645.9 | 172,019.3 | **149,701.0** | **`30.04×`** (`-13.0%`) | Single-dispatch 83-moment Crout `LDL^T` WLS + `.toBufs` & `Solver.loop` (`#131`, `#135`, `#170`) |
| [`lam_hullwave/hullwave_grad.lay`](../lam_hullwave/hullwave_grad.lay) | 5 | 117 | 8,440.5 | 869.2 | 9,309.7 | 199,634.0 | 155,366.8 | **135,642.5** | **`1.47×`** (`-12.7%`) | `Solver.krylovLinearSolve`, `.stencil6`, `.toBufs`, `@grad(remat)` (`-251` dynamic dispatches, `-3.6 MB` DRAM, `#168`) |
| [`lam_hullwave/hullwave_vlm_grad.lay`](../lam_hullwave/hullwave_vlm_grad.lay) | 2 | 34 | 1,087.0 | 110.7 | 1,197.7 | 111,818.3 *(1k)* | 111,711.8 *(2k)* | **100,950.3** *(2k)* | **`1.77×`** *(1k matched; `-9.6%` 2k)* | `Solver.krylovLinearSolve` + `.toBufs` (`#169`), hoisted `O(NB)` prep & flattened `[NE]` edges |
| [`lam_hullwave/hullwave.lay`](../lam_hullwave/hullwave.lay) | 14 | 110 | 12,341.0 | 949.6 | 13,290.6 | 76,014.0 | 43,748.2 | **37,829.9** | **`2.01×`** (`-13.5%`) | `.stencil6` + sparse-band LCA load-sinking (`hw2_ghost_apply_f32` **`1.99×` Metal GPU / `2.97×` C99** at `64³`, `-58%` `W_dyn`, `-75%` scratch RAM, `#170`, `#192`) |
| [`lam_hullwave/hullwave_rk4.lay`](../lam_hullwave/hullwave_rk4.lay) | 8 | 58 | 4,832.0 | 382.6 | 5,214.6 | 12,487.0 | 5,050.5 | **4,523.3** | **`2.76×`** (`-10.4%`) | Fused `.toBufs` RK4 / waterplane fill passes & hoisted loop stages (`#170`) |
| [`lam_hullwave/hullwave_steady.lay`](../lam_hullwave/hullwave_steady.lay) | 6 | 27 | 1,387.0 | 104.9 | 1,491.9 | 9,340.0 | 3,524.1 | **3,235.2** | **`2.89×`** (`-8.2%`) | `.toBufs` + `Solver.loop` Kelvin preconditioner & 2D sweeps (`#170`) |
| [`lam_hullwave/hullwave_coupled.lay`](../lam_hullwave/hullwave_coupled.lay) | 12 | 32 | 3,585.0 | 264.0 | 3,849.0 | 2,320.0 *(8k)* | 1,899.4 *(12k)* | **1,869.5** *(12k)* | **`1.24×`** (`-1.6%`, +4k) | Fused coupled `psi0` RHS + irregular JONSWAP directional sea targets & budgets (`#170`) |
| **Subtotal (Matched 9 `lam_hullwave` Corpora)** | **89** | — | **51,256.5** | **4,504.6** | **55,761.1** | **5,429,048.2** | **855,321.9** | **755,328.2** | **`7.19×`** (`-11.7%` vs `20381a9`) | *(2k matched; `813,477.6` 1k-only at `20381a9`)* |
| **Matched 25-Corpus Total (24 Fixture Corpora + Raymarcher)** | **243** | — | **170,679.5** | **14,962.5** | **185,642.0** | **10,880,410.3** | **1,865,993.8** | **1,579,470.3** | **`6.89×`** (`-15.4%` vs `20381a9`) | — |

### C. Newly Added CAD, Propeller & 3-DOF Foiling Corpora (All `-strict-perf` & Budgeted)

| Corpus Module | Kernels | Methods | `L_compute` | `L_plumbing` | `L_static` | `W_dyn_total` (`9ec4357`) | Key Delivered Wins |
|---|---:|---:|---:|---:|---:|---:|---|
| [`lam_hydro/hull_cad.lay`](../lam_hydro/hull_cad.lay) | 9 | 45 | 5,615.0 | 419.2 | 6,034.2 | **245,802.3** | Differentiable parametric hull NURBS/mesh CAD; `.toBufs` sibling map fusion, `0` `PERF_*` warnings & budgets (`#187`) |
| [`lam_hullwave/hullwave_grad_foiling.lay`](../lam_hullwave/hullwave_grad_foiling.lay) | 6 | 135 | 10,617.5 | 1,062.0 | 11,679.5 | **226,098.9** | Coupled 3-DOF hull + hydrofoil steady equilibrium `@grad`; `126 -> 0` `PERF_*`, `-209` dynamic dispatches, `.bwd` static `561 -> 487`, `-2.78 MB` DRAM (`#190`) |
| [`lam_hullwave/prop_vlm_grad.lay`](../lam_hullwave/prop_vlm_grad.lay) | 1 | 32 | 931.0 | 73.9 | 1,004.9 | **26,894.7** | Differentiable `@grad` lifting-surface propeller optimization with `Solver.krylovLinearSolve` + `.toBufs` (`#169`) |
| [`lam_sdf_brick/sdf_mesh_bake.lay`](../lam_sdf_brick/sdf_mesh_bake.lay) | 4 | 35 | 636.0 | 54.5 | 690.5 | **2,655.7** | Two-level narrow-band SDF brick mesh baking; `selectPrec(1.0e-6, 1.0e-12)` + hardware `atan2` in `meshTriSolidAngle`, `0` `PERF_*` warnings & budgets (`#187`) |
| [`lam_hullwave/prop_cad.lay`](../lam_hullwave/prop_cad.lay) | 3 | 34 | 1,297.0 | 86.3 | 1,383.3 | **2,181.5** | AP214 NURBS/STL/PFF propeller CAD export; `.toBufs` fusion (`-60%` dispatches), `0` `PERF_*` warnings & budgets (`#187`) |
| **Subtotal (5 New CAD / Propeller / Foiling Corpora)** | **23** | — | **19,096.5** | **1,695.9** | **20,792.4** | **503,633.1** | — |
| **Grand Total (All 30 Corpora: 29 Fixture + Raymarcher)** | **266** | — | **189,776.0** | **16,658.4** | **206,434.4** | **2,083,103.3** | **`0` `[PERF_*]` warnings across 30/30 corpora** |

---

## 2. Wave 2 Compiler & Hardware Benchmark Verification (`74ff23a` vs `9ec4357`)

### A. Live `64³` (`N = 262,144` Cells) Apple Silicon Metal GPU & C99 Throughput

Measured via `lam compile -target bench` (`bench_metal` on Apple Silicon GPU with `MTLMathFloatingPointFunctionsPrecise` / `fastMathEnabled = NO`, and `bench_c` compiled with `clang -O3 -std=c99`, median of 5 trials × 120–200 GPU iterations / 15–40 C99 iterations after warm-up, `fault = 0x0`):

| Kernel (`64 × 64 × 64`, `N = 262,144`) | Apple Metal GPU (`74ff23a`) | Apple Metal GPU (`9ec4357`) | Metal Speedup | C99 CPU (`74ff23a`) | C99 CPU (`9ec4357`) | C99 Speedup | Generated C99 / MSL Lines |
|---|---:|---:|---:|---:|---:|---:|---|
| `hw2_ghost_apply_f32` (`lam_hullwave`) | `0.5450 ms` | **`0.2741 ms`** | **`1.99×`** (`-49.7%`) | `1.4705 ms` | **`0.4954 ms`** | **`2.97×`** (`-66.3%`) | `.stencil6` + LCA sparse-band (`7 -> 1` interior loads, `-75%` scratch RAM) |
| `u4_sdf_d3q19_sa_urans_step` (`lam_urans`) | `0.4790 ms` | **`0.4347 ms`** | **`1.10×`** (`-9.2%`) | `3.8478 ms` | **`2.2353 ms`** | **`1.72×`** (`-41.9%`) | C99 `11,914 -> 10,054` (`-15.6%`) \| MSL `9,929 -> 7,758` (`-21.9%`) |
| `les4_sdf_d3q19_les_step` (`lam_les`) | `0.3757 ms` | **`0.3505 ms`** | **`1.07×`** (`-6.7%`) | `2.2684 ms` | **`1.0424 ms`** | **`2.18×`** (`-54.0%`) | C99 `11,692 -> 10,005` (`-14.4%`) \| MSL `9,922 -> 7,689` (`-22.5%`) |

### B. Checked-In Metal Shader & Revolve-16 VJP Codegen Reductions

| Checked-In Artifact | PR `#165` (`lam @ 9716f58`) | Post-Track 1 (`b08eaef`) | Post-Track 2 (`lam @ 9ec4357`) | Net Change vs PR `#165` | Primary Driver |
|---|---:|---:|---:|---:|---|
| `lam_les/generated_les4_step.metal` | 2,574 | 2,574 | **1,978** | **`-596` (`-23.2%`)** | LCA dominator `stateGrid` `92 B -> 4 B` interior struct load-sinking + 3D coord CSE |
| `lam_urans/generated_u4_urans.metal` | 2,516 | 2,542 | **1,998** | **`-518` (`-20.6%`)** | LCA dominator `stateGrid` `92 B -> 4 B` interior struct load-sinking + 3D coord CSE |
| `lam_seakeeping/generated_seakeeping_pipeline.metal` | 26,602 | 24,966 | **23,542** | **`-3,060` (`-11.5%`)** | `.stencil6`/`.toBufs` (`-1,636`) + LCA dominator load-sinking (`-1,424`) |
| `lam_interfoam/generated_interfoam_pipeline.metal` | 20,445 | 19,515 | **18,861** | **`-1,584` (`-7.7%`)** | `.stencil6`/`.toBufs` (`-930`) + LCA dominator load-sinking (`-654`) |
| `lam_vof/generated_vof3d_pipeline.metal` | 3,230 | 3,280 | **3,082** | **`-148` (`-4.6%`)** | `.stencil6` + LCA dominator load-sinking (`-17.9%` vs `74ff23a`) |
| Other 4 snapshots (`ad2`, `2dof`, `k3`, `k5`) | 17,323 | 17,512 | **17,390** | `+67` (`+0.4%`) | Multi-output `.toBufs` + LCA tuple/field sinking |
| **Total (All 9 Checked-In `.metal` Shaders)** | **72,690** | **70,389** | **66,851** | **`-5,839` (`-8.0%`)** | **`-2,301` (Track 1) + `-3,538` (Track 2)** |
| `sk_evolve_two_level_fsi_f64.vjp` (`kernel.c`) | ~667,000 | 215,333 | **197,984** | **`-469k` (`-70.3%`)** | `@grad(remat)` Revolve-16 stage rematerialization (`#191`) + LCA load-sinking (`#192`) |

---

## 3. Completed Optimization, Compiler & Enforcement PRs

### A. `electricshipwrights/laminate` Compiler PRs (`#54`–`#59`, `#62`, `#66`, `#67`)

| PR | Scope | Delivered Language Construct, Static Check, or Codegen Optimization |
|---|---|---|
| `laminate#54` | `.lay` multi-output fusion | `.toBufs` (2..8 tuple outputs in a single GPU/CPU map dispatch) + `[PERF_SIBLING_MAP_FUSION]` & `[PERF_UNFUSED_MULTIOUT]` |
| `laminate#55` | 3D stencil primitive & lint | First-class `.stencil6(dims, halo)` (`Stencil6[T]` view) + `[PERF_MANUAL_STENCIL_GATHER]` static detector |
| `laminate#56` | Loop-invariant hoisting & bounded loops | `Solver.loop(s, K)` unrolled/bounded stage loop + `[PERF_INVARIANT_LOOP_STAGE]` lint |
| `laminate#57` | F32 precision lint | `[PERF_F32_SUB_ULP_TOL]` static lint for sub-ULP F32 solver tolerances, finite-difference steps, and thresholds |
| `laminate#58` | Implicit linear & 2×2 nonlinear solvers | `Solver.krylovLinearSolve` (custom-VJP implicit linear adjoint) & `Solver.broyden2x2` |
| `laminate#59` | Reverse-mode AD rematerialization | `@grad(remat)` checkpointed stage rematerialization + `[PERF_AD_REMAT_CANDIDATE]` lint |
| `laminate#62` | Strict perf gates & budgets | `lam check -strict-perf` + per-problem `max_dispatches` & `max_w_dyn` regression budgets in `problems.json` |
| `laminate#66` | Dominator-sunk lazy `View` loads | Exact LCA lazy element/field/array load-sinking across `View.map`/`Stencil6`/`shift3d`, scoped 3D coord CSE, and boundary-safe `Halo.Zero` (`if (inB)`) |
| `laminate#67` | Sub-ULP zero-guard refinement & CLI | Exact `FLT_MIN` (`0x1p-126`) subnormal FTZ detection, polarity-aware singularity/clamp zero-guards, binding-scoped `selectPrec` dead-arm tracking, and `lam stats -strict-perf` |

### B. `electricshipwrights/laminate-physics` PRs (`#103`–`#191`, `#192`)

| PR | Branch | Scope | Verified Result |
|---|---|---|---|
| `#103`–`#121` | Wave 1 core CFD & BEM (`16` PRs) | `lam_interfoam`, `lam_rankine`, `stdlib/vof`, `lam_wave_ib`, `stdlib/cutcell`, `lam_les`, `lam_urans`, `lam_hydro`, `stdlib/sdf_{foil,brick}`, `lam_seakeeping`, `lam_kochin`, `lam_ad`, `lam_froude` | Reduced original 15 fixture corpora from `5.45M -> 1.01M` `W_dyn` (**`5.39×`**, `-81.5%`) |
| `#130`–`#151` | Wave 1 `lam_hullwave` M1–M8 (`12` PRs) | `lam_hullwave/hullwave{,_rk4,_coupled,_steady,_surface,_vlm,_vlm_grad,_grad,_grad_2dof}.lay` | Reduced `lam_hullwave` M1–M8 from `5.43M -> 813.5k` `W_dyn` (**`6.67×`**, `-85.0%`; `hullwave_surface` `26.14×`, `hullwave_vlm` `1.63×`, `hullwave_grad*` `3.5×–4×` faster `.vjp` compile) |
| `#165` | `chore/bump-lam-9716f58` | `laminate.toml`, `requirements.txt`, Metal snapshots | Upgraded compiler pin to `lam @ 9716f58` (`laminate` `#54`–`#59`, `#62`) |
| `#167` | `perf/lbm-vof-stencil6` | `lam_les`, `lam_urans`, `lam_vof`, `stdlib/lbm` | Adopted `.stencil6`/`.toBufs`, cleared all `PERF_*` lints, added `max_dispatches`/`max_w_dyn` budgets |
| `#168` | `perf/hullwave-grad-constructs` | `lam_hullwave/hullwave_grad{,_2dof,_ops}.lay` | Adopted `Solver.krylovLinearSolve`, `.stencil6`, `.toBufs`, `@grad(remat)` (`-251` dynamic dispatches, `-3.6 MB` DRAM, `-12.7%` `W_dyn`) |
| `#169` | `perf/rankine-waveib-vlmgrad-solvers` | `lam_rankine`, `lam_wave_ib`, `hullwave_vlm_grad`, `prop_vlm_grad` | Adopted `Solver.krylovLinearSolve` + `Solver.broyden2x2` + `.toBufs` (`wave_ib` **`-38.4%`** `W_dyn`, `rankine` **`-28.9%`** `W_dyn`) |
| `#170` | `perf/hullwave-m1-m7-constructs` | `lam_hullwave/hullwave{,_rk4,_coupled,_steady,_surface,_vlm}.lay` | Adopted `.stencil6`, `.toBufs`, `Solver.loop` (`hw2_ghost_apply` `-58%` `W_dyn` & `-75%` scratch RAM; `hullwave` `-13.5%`, `surface` `-13.0%`, `vlm` `-10.2%`) |
| `#171` & `#179` | `perf/remaining-corpora-strict-perf` | `lam_ad`, `lam_kochin`, `lam_froude*`, `lam_hydro`, `lam_sdf_{brick,foil}` | Cleared all `PERF_*` warnings and added `max_dispatches` & `max_w_dyn` budgets across 8 remaining core corpora |
| `#187` | `perf/strict-perf-ci-and-cad-corpora` | `bazel/lam_test_runner.py`, `bazel/lam.bzl`, `prop_cad`, `sdf_mesh_bake`, `hull_cad` | Cleared all 50 CAD `PERF_*` lints (`prop_cad` `-60%` disp), added budgets, and enabled **zero-exemption `-strict-perf` CI across 30/30 corpora** |
| `#189` | `perf/cutcell-interfoam-stencil6-strict-perf` | `stdlib/cutcell.lay`, `stdlib/tests.lay`, `lam_interfoam/*` | Cleared all `345 -> 0` `PERF_*` warnings (`std18` `-50%` disp, `std21` static `131 -> 34`, `if0` static `34 -> 12`, `if4_*_mg` static `134 -> 37`), added budgets |
| `#190` | `perf/hullwave-grad-foiling-strict-perf` | `lam_hullwave/hullwave_grad_foiling.lay` | Cleared `126 -> 0` `PERF_*` warnings (`-209` dynamic dispatches, `.bwd` static `561 -> 487`, `-2.78 MB` DRAM), added budgets |
| `#191` | `perf/seakeeping-stencil6-strict-perf` | `lam_seakeeping/seakeeping.{lam,lay}`, `stdlib/rigid6dof.lam` | Cleared `42 -> 0` `PERF_*` warnings, adopted `.stencil6`, `.toBufs` (`-12/-13` disp), `@grad(remat)` (`-68%` Revolve-16 VJP C99 lines), added budgets |
| `#192` | `perf/bump-laminate-load-sinking-strict-perf` | `laminate.toml`, `bazel/lam_test_runner.py`, 9 `generated_*.metal` snapshots | Pinned `lam @ 9ec4357` (`laminate#66`, `#67`), switched `compile_only` CI to `lam stats -strict-perf`, refreshed 9 Metal snapshots (`-3,538` MSL lines from LCA load-sinking & 3D coord CSE) |

---

## 4. Remaining Structural Follow-Ups (Post-Wave-2 Backlog)

With **30/30 corpora enforcing `-strict-perf` + `max_dispatches`/`max_w_dyn` budgets in CI** and lazy dominator load-sinking active in the compiler, remaining large gains are algorithmic/architectural:

1. **Dense `O(M²)` BEM / VLM far-field compression (`lam_rankine` `262.0k`, `hull_cad` `245.8k`, `hullwave_vlm` `156.2k`, `hullwave_vlm_grad` `101.0k`)**: Local panel arithmetic, shared-edge Biot–Savart, and implicit `Solver.krylovLinearSolve`/`Solver.broyden2x2` adjoints are now fused and budgeted; scaling to `>10⁴` panels requires hierarchical Barnes–Hut / FMM or block-preconditioned Krylov matvecs.
2. **Coupled steady free-surface `@grad` solvers (`hullwave_grad_foiling` `226.1k`, `hullwave_grad_2dof` `165.3k`, `hullwave_grad` `135.6k`)**: Implicit Krylov adjoints, `.stencil6` MG smoothers, `.toBufs` fusion, and `@grad(remat)` eliminated `-209` to `-251` dynamic dispatches and `-2.8` to `-3.6 MB` DRAM per call; remaining primal `W_dyn` is dominated by per-iteration two-level `SDFBrick` face queries and Anderson fixed-point outer steps.
3. **`lam_seakeeping/seakeeping.lay` compilation-unit split (`L_static = 33.0k`, `20` kernels)**: `@grad(remat)` and LCA load-sinking cut Revolve-16 VJP C99 codegen by `-70.3%` (`~667k -> 198k` lines) and Metal pipeline codegen by `-11.5%` (`26,602 -> 23,542` lines); splitting forward packed F32 `sk0..sk6` from differentiable two-level FSI/6-DOF corpora would further speed cold C99/`c-emu` builds without changing runtime `W_dyn`.
