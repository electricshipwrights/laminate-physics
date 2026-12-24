# Laminate Physics — `lam stats` Repository-Wide Performance Audit

This audit ran `lam stats -corpus <file>.lay [-problems <file>.json]` across all **16 `.lay` corpora** (**149 kernels**, up from 103 in the prior [`c352369`](https://github.com/electricshipwrights/laminate-physics/commit/c352369) audit) on `main` (`282f604`, pinned compiler `lam @ 7913a27`), analyzing:
- **Static Cost Ledger** (`L_compute`, `L_plumbing`, `L_static`, helper method sizes)
- **Dynamic Op Cost** (`W_dyn` hardware-aligned ops per primary work item)
- **`.lay` Stage & Memory Ledger** (`max_dispatches`, `dispatches/call`, intermediate buffer allocations, DRAM read/write bytes, peak scratch RAM)

---

## 1. Repository-Wide `lam stats` Baseline (`main @ 282f604`)

| Corpus Module | Kernels | Methods | `L_compute` | `L_plumbing` | `L_static` | `W_dyn_total` | Δ `W_dyn` vs `c352369` | Notable Stage / Memory Pressure |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| [`lam_rankine/rankine.lay`](../lam_rankine/rankine.lay) | 5 | 129 | 2,481.0 | 184.6 | 2,665.6 | **2,387,717.5** | **-46%** (`1.84×`) | `r5` `262` disp/call, `11` intermed., `340 KB` DRAM (`W_dyn = 1.92M`) |
| [`lam_interfoam/interfoam.lay`](../lam_interfoam/interfoam.lay) | 21 | 262 | 9,138.5 | 819.8 | 9,958.2 | **1,030,968.6** | *(+13 kernels)* | `if0_sdf_two_level_craft_geom`: **`978k` `W_dyn`**, `99` disp/call, `491 KB`; `if4_pcg` `154` disp |
| [`lam_hydro/hydrostatics.lay`](../lam_hydro/hydrostatics.lay) | 8 | 113 | 2,681.0 | 223.7 | 2,904.7 | **606,209.1** | **-91%** (`11.5×`) | `g5`/`g6` `~280k` `W_dyn` each; `m2` `73.7` disp/call (`42k` `W_dyn`) |
| [`lam_sdf_foil/sdf_foil_test.lay`](../lam_sdf_foil/sdf_foil_test.lay) | 9 | 222 | 8,305.5 | 615.4 | 8,920.9 | **586,412.2** | **-72%** (`3.52×`) | `h105_craft_sample_f64` `158k`, `h105_sdf2_f64` `92.5k` (`15.8k` F32); `h105_craft_volume` `10` intermed. |
| [`lam_wave_ib/wave_ib.lay`](../lam_wave_ib/wave_ib.lay) | 4 | 96 | 3,421.5 | 326.1 | 3,747.6 | **350,200.0** | *(+`nx=130` test)* | `wave_ib_equilibrium_f64`: **16,662 disp/call**, `33.4 MB`; `wave_ib_forces_f64`: `3,042` disp, `117` intermed., `35.4 MB` |
| [`lam_seakeeping/seakeeping.lay`](../lam_seakeeping/seakeeping.lay) | 19 | 438 | 20,448.5 | 1,787.5 | **22,236.0** | **152,490.1** | *(+7 kernels)* | Highest `L_static`; `sk_evolve_two_level_fsi_f64` **`1,042` disp**, `101` intermed., `2.62 MB`; `6dof_f64` `64.5k` `W_dyn` |
| [`lam_ad/kochin_ad.lay`](../lam_ad/kochin_ad.lay) | 6 | 62 | 1,053.5 | 105.7 | 1,159.2 | **117,877.9** | **-16%** (`1.19×`) | `ad2_mesh_vertex_grad` `58,002` `W_dyn`; `kochinMeshRw` `8` disp, `4` intermed. |
| [`lam_froude/froude.lay`](../lam_froude/froude.lay) | 12 | 133 | 2,025.0 | 173.4 | 2,198.4 | **59,615.2** | **-35%** (`1.54×`) | `f5_katz_plotkin_4img_jac` `25,314` `W_dyn`; `quad1Img` AD shrunk `14,676 -> 249` lines |
| [`stdlib/tests.lay`](../stdlib/tests.lay) | 20 | 270 | 6,009.5 | 482.9 | 6,492.4 | **51,466.7** | *(+12 kernels)* | Unit harness (`std19_rigid6dof` `24.1k`, `std20_spalding_wall_law` `5.7k`, `std18_cutcell_ops` `15` disp) |
| [`lam_kochin/kochin.lay`](../lam_kochin/kochin.lay) | 5 | 48 | 710.0 | 66.9 | 776.9 | **40,758.6** | **-12%** (`1.14×`) | `k4` `7` disp (`3` intermed., down from `9`/`5`); `k3` `6` disp (`3` intermed.) |
| [`lam_urans/urans.lay`](../lam_urans/urans.lay) | 10 | 187 | 5,299.0 | 454.4 | 5,753.4 | **20,227.0** | *(+5 SDF kernels)* | `u0_sdf_two_level_craft_geom` `14.6k`; `u4_sdf` **`2,038`** vs `u4` `508` (`4.0×`) |
| [`lam_les/les.lay`](../lam_les/les.lay) | 9 | 186 | 5,089.0 | 443.9 | 5,532.9 | **20,161.6** | *(+4 SDF kernels)* | `les0_sdf_two_level_craft_geom` `14.6k`; `les4_sdf` **`1,968`** vs `les4` `455` (`4.3×`) |
| [`lam_sdf_brick/sdf_brick_test.lay`](../lam_sdf_brick/sdf_brick_test.lay) | 9 | 110 | 5,146.5 | 418.8 | 5,565.2 | **12,245.2** | **-51%** (`2.04×`) | `two_level_chi_f32` `396.5` (was `1,443`, `3.6×` faster!); `brick_chi_f32` `360.4` (`3.8×` faster) |
| [`lam_froude/froude_stage1.lay`](../lam_froude/froude_stage1.lay) | 6 | 94 | 1,714.0 | 142.9 | 1,857.0 | **10,711.9** | **-12%** (`1.14×`) | `bodyDual3NearPairs` `4,451`, `wakeDual3_4Img` `3,233` |
| [`lam_vof/vof3d.lay`](../lam_vof/vof3d.lay) | 3 | 87 | 2,974.5 | 275.6 | 3,250.2 | **4,300.5** | `+86%` *(VOF compress)* | `vof1`/`vof2` unchanged (`845`/`839`); `vof3` grew to `2,617` `W_dyn`, `19` disp (`cutVofCompressFaceFlux`) |
| [`lam_sdf_brick/sdf_raymarch.lay`](../lam_sdf_brick/sdf_raymarch.lay) | 3 | 188 | 11,081.0 | 844.5 | **11,925.5** | *(no problems.json)* | `L_stat +42%` *(+1 kernel)* | `#2` highest `L_static` (`2684 + 1771 + 1329`), `8` full-frame intermediates (`144*N B`) |

**Progress since the prior `c352369` audit**:
- **Total repository `W_dyn`** dropped from `14.08M` to **`5.45M` (-61%)** despite adding **46 new kernels** (`103 -> 149`).
- **Completed wins** from PRs #38–#75: `lam_hydro` **11.5× faster** (`6.97M -> 606k`), `lam_sdf_foil` **3.52× faster** (`2.06M -> 586k`), `lam_sdf_brick` **2.04× faster** (`two_level_chi_f32` **3.6×**), `lam_rankine` **1.84× faster** (`r5` dispatches `600 -> 262`), `lam_froude` **1.54× faster** (`quad1Img` AD code shrunk **59×**, `14,676 -> 249` lines), `sk4_prgh_poisson` `420 -> 240` `W_dyn`, `les4_d3q19_les_step` `668 -> 455` `W_dyn`, `lam_kochin` `k4` `9 -> 7` dispatches, and `wave_ib_equilibrium_f64` `18,560 -> 16,662` dispatches (`wave_ib_forces_f64` totals rose only because PR #52 added larger `nx=10/130` fixtures).
- **New hotspots & unaddressed items**: The dominant costs on `main` now come from (1) newly added **SDF cut-cell / Spalding wall-model** kernels in `interfoam`, `urans`, and `les`, (2) the **4-level MG-PCG** pressure projection in `stdlib/cutcell.lay`, (3) **remaining algorithmic/dispatch waste** in `rankine`, `sdf_foil`, `wave_ib`, and `hydrostatics`, and (4) **unimplemented items from the prior audit** (`if1a/1b` & `sk1a/1b` per-axis VOF fusion, `vof1/2`, `Vec3./` & `Complex./`, `sdf_raymarch` full-frame intermediates).

---

## 2. Prioritized Performance Improvements (Current `main`)

### Tier 1 — High-Impact Algorithmic & Dispatch Bottlenecks (`2×–50×` Speedup Potential)

#### 1. `lam_interfoam/interfoam.lay`: Unconditional 83-Pass Full-Grid Sub-Sampling in `if0_sdf_two_level_*_geom` (`W_dyn = 977,960` craft / `35,555` brick, `99` Dispatches/Call)
* **Evidence from `lam stats`**:
  - `if0_sdf_two_level_craft_geom`: **`W_dyn = 977,960.2`** (**95%** of `interfoam`'s total `W_dyn`!), **`99.0` dispatches/call**, `18` intermediates, `491 KB` DRAM on a tiny test grid.
  - `if0_sdf_two_level_geom`: **`W_dyn = 35,554.8`**, **`99.0` dispatches/call**, `491 KB` DRAM.
* **Root Causes**:
  1. **Evaluates the full SDF + 4 analytic H105 Newton-solved foils 84 times on 100% of grid cells, including far-field fluid/solid cells**: In [`if0_sdf_two_level_geom`](../lam_interfoam/interfoam.lay#L325-L347) and [`if0_sdf_two_level_craft_geom`](../lam_interfoam/interfoam.lay#L350-L373), `Solver.evolve((acc0, 0), 83, 1)` runs **83 separate full-grid dispatches** (75 face-quadrature + 8 cell-interior offsets via `ifSdfSampleOffset`), calling `sampleTwoLevelPhiView` / `sampleTwoLevelCraftPhiViewPrimal` on **every cell in the 3D domain** — even when `|phi_center| > 1.5 * dxPhys` (`~97%–99%` of a CFD tank!). For any signed distance field (`|∇φ| ≤ 1`), if `phi_center > 1.0 * dxPhys` (or `< -1.0 * dxPhys`), all 83 offset samples (`max offset = √(0.5² + 0.4² + 0.4²) = 0.755 * dx`, plus `0.1 * dx` ramp width) are guaranteed identically `open = 1.0, solid = 0.0` (or `open = 0.0, solid = 1.0`)!
  2. **83 full-grid DRAM round-trips of `acc: Buf[(Vec3[F32], F32), N]`**: Each `Solver.evolve` step reads and writes `16*N B` across the entire 3D grid (`83 × 32 B = 2.66 KB/cell` of DRAM traffic just for `acc`!).
  3. **Gradient-computing hull lookup inside `sampleTwoLevelCraftPhiViewPrimal`**: [`stdlib/sdf_foil.lay:sampleTwoLevelCraftPhiViewPrimal`](../stdlib/sdf_foil.lay#L441) calls `sampleTwoLevelPoints(...).map { s => s.phi }` — computing full 3D analytical gradients `dPhi` and discarding them on all 84 samples!
  4. **`ifSdfGeomCells` adds 14 extra full-grid dispatches**: [`ifSdfSealAxisBuf`](../lam_interfoam/interfoam.lay#L275-L300) runs 4 dispatches per axis (`t`, `t_max`, `change`, `sealedOpen`) × 3 axes + `solid` + final combine = `14` dispatches.
* **Recommendations**:
  - **Narrow-band early-out using cell-center `phi`**: Compute cell-center `phi` once, then skip all 83 sub-sample evaluations whenever `phi.abs > 1.15 * dxPhys` (setting `acc = (Vec3(25, 25, 25), 0)` for `phi > 0` and `(Vec3(0, 0, 0), 1)` for `phi < 0` directly). Even better, fold the 83 sub-samples inside a **single** (or 4-chunk) narrow-band `if (phiC.abs <= band)` pass over `phi.view` instead of 83 `Solver.evolve` dispatches — cutting `if0_sdf_two_level_*_geom` from **`99` dispatches to `~15` dispatches** and reducing `W_dyn` and DRAM by **`20×–50×`** on realistic CFD domains!
  - Fix `sampleTwoLevelCraftPhiViewPrimal` (and `sampleTwoLevelCraftChiView*`) to call value-only `sampleTwoLevelPhiView` instead of `sampleTwoLevelPoints`.

---

#### 2. `stdlib/cutcell.lay`, `lam_interfoam/interfoam.lay`, & `lam_seakeeping/seakeeping.lay`: MG-PCG `vm` Double-Dispatch, Full-`N` Coarsest-Level Zero-Writes, & Cut-Cell FSI Overhead
* **Evidence from `lam stats`**:
  - `sk_evolve_two_level_fsi_f64`: **`1,042.0` dispatches/call**, **`101` intermediates**, **`2.62 MB` DRAM** (`W_dyn = 28,323`; `f32`: `912` disp, `1.15 MB`).
  - `sk_evolve_two_level_6dof_f64`: **`W_dyn = 64,480.3`**, **`653.0` dispatches/call**, **`98` intermediates**, `1.62 MB` DRAM (`f32`: `575` disp, `11.7k` `W_dyn`).
  - `sk4_prgh_poisson_pcg`: **`240.7` dispatches/call**, **`55` intermediates**, **`1.30 MB` DRAM** (`W_dyn = 4,285`).
  - `if4_prgh_poisson_pcg`: **`154.0` dispatches/call**, **`55` intermediates**, `324 KB` DRAM (`W_dyn = 2,694`).
  - `vof3_evolve_two_level_f64`: jumped from `W_dyn = 629 -> 2,617`, `19` dispatches/call.
* **Root Causes**:
  1. **Redundant `vm = v * active` dispatch on EVERY PCG iteration**: Both [`cutPoissonApply`](../stdlib/cutcell.lay#L517-L542) and [`cutPoissonApplyPeriodic`](../stdlib/cutcell.lay#L560-L585) still materialize `vm = v * pFree` (or `v * active`) to a full-grid `Buf[T, N]` before shifting — costing **`2` full-grid dispatches + `1` intermediate buffer per PCG iteration**. Yet `mgL0 = cutMgBuildLevel0*` **already pre-multiplied `cX/cY/cZ` by `ac * aNbr`** and stored `diagInfo`! Applying the operator directly from `mgL0` (without `vm`) eliminates **1 full-grid dispatch and 1 full-grid DRAM round-trip on every single PCG iteration**.
  2. **`cutMgCoarseSolve6` accounts for 50% of V-cycle dispatches writing `99.8%` zeros**: [`cutMgVcycle4`](../stdlib/cutcell.lay#L1174-L1199) takes `24` dispatches/iter, of which **`12` dispatches** are [`cutMgCoarseSolve6`](../stdlib/cutcell.lay#L1136-L1147) running on Level 3 (`nc3 = N / 512`). Because coarse buffers share fine-grid ABI length `N`, every single coarse half-sweep launches `N` threads and writes `zeroT` to `99.8%` of DRAM (`[nc3 .. N-1]`) — **`12 * N` floats written per V-cycle** just for the tiny L3 grid!
  3. **9 unconditional setup dispatches for closed-domain detection**: [`cutPinClosedDomainPeriodic`](../stdlib/cutcell.lay#L587-L632) runs 5 dispatches (`totalExt.sum`, `bFaceSum.toBuf`, `maxB.fold`, `pinIdx.fold`, `activeEff.toBuf`) and `if4`/`sk4_prgh_poisson_pcg` run 4 more (`nAct`, `rhsRaw`, `rhsMean`, `pPin`) on **every pressure solve**, even on open-atmosphere / wave-maker / sponge tanks where `totalExt > 1e-12` (`isClosed == 0`)! Guarding the pinning/mean-subtraction block behind `if (totalExt <= 1e-12)` (host-side scalar branch) skips **`6` full-grid dispatches + `2` full-grid buffers** on every open-domain step.
  4. **Unconditional `cutVofNormal` + `42` `sqrt`s/cell in `cutVofStepView` even when `cAlphaSmooth == 0.0`**: [`cutVofStepView`](../stdlib/cutcell.lay#L239-L287) calls [`cutVofCompressFaceFlux`](../stdlib/cutcell.lay#L214-L234) on all 6 faces unconditionally (7 `sqrt`s/face × 6 = **42 `sqrt`s/cell**, including computing `(vc*vc + 1e-12).sqrt` **twice** for `vcPos` and `vcNeg`!), and callers run the full [`cutVofNormal`](../stdlib/cutcell.lay#L182-L205) dispatch even when `cAlphaSmooth == 0.0`!
  5. **4-dispatch `skCutEvalWaveTarget` called unconditionally inside `Solver.evolve` (`seaEnable == 0`)**: [`sk_evolve_two_level_fsi_f64/f32`](../lam_seakeeping/seakeeping.lay#L687) and [`sk_evolve_two_level_6dof_f64/f32`](../lam_seakeeping/seakeeping.lay#L954) always call 4-dispatch [`skCutEvalWaveTarget`](../lam_seakeeping/seakeeping.lay#L387-L473) (2 `reduce2d` passes + recomputing `wK`, `psi`, `cos(psi)`, `etaP` twice!) instead of 1-dispatch `skCutEvalWaveTargetStokes` (or 0 dispatches in calm water when `wave._1._1 == 0 && seaEnable == 0`).
  6. **6–7 per-step craft-CSG dispatches in `sk_evolve_two_level_6dof_*` & `sk_step_two_level_6dof_f64`**: [`sampleTwoLevelCraftChiInLoop`](../stdlib/sdf_foil.lay#L500-L522) materializes `p0 -> p1 -> p2 -> p3 -> p4 -> chi` (6 full-grid buffers/step!) even when all 4 foils have `active == false`; and `sk_step_two_level_6dof_f64` (not `@grad`, not in `Solver.evolve`) calls it unnecessarily instead of `sampleTwoLevelCraftChi` / `sampleTwoLevelCraftChiViewPrimal`.
* **Recommendations**:
  - Add a single-dispatch `cutMgApplyLevel0(mgL0, v)` for `Solver.pcg` (eliminating `vm.toBuf` on every PCG iter) and guard `cutPinClosedDomainPeriodic` pinning + mean-removal behind `if (totalExt <= 1e-12)` (`-6` setup dispatches on open domains).
  - Deduplicate `(vc*vc + 1e-12).sqrt` inside `cutVofCompressFaceFlux` (`-6` `sqrt`s/cell) and skip `cutVofNormal` + compression when `cAlphaSmooth == 0.0` (huge win on `vof3` and calm/no-compression `sk_evolve_*`).
  - Explore fewer L3 sweeps (`cutMgCoarseSolve2`/`4` or adaptive 3-level V-cycle for small grids) and hoist `seaEnable == 0` / calm-water fast-paths in `sk_evolve_two_level_*`; switch `sk_step_two_level_6dof_f64` to `sampleTwoLevelCraftChi`.

---

#### 3. `lam_rankine/rankine.lay`: Still `#1` in `W_dyn_total` (`2,387,718`; `r5_rankine_equilibrium` = `1,924,987`, `262` Dispatches/Call)
* **Evidence from `lam stats`**:
  - `r5_rankine_equilibrium`: **`W_dyn = 1,924,987.1`**, **`262.0` dispatches/call**, `11` intermediates, `340 KB` DRAM.
  - `r4_rankine_fs_loads`: `W_dyn = 259,719.8`, `25` dispatches, `15` intermediates; `r3_rankine_fs_solve`: `W_dyn = 189,811.1`, `18` dispatches, `11` intermediates.
* **Root Causes**:
  1. **Rigid-body-invariant direct `NB × NB` body-to-body potential recomputed on EVERY `r5` attitude iteration**: In [`r5_rankine_equilibrium`](../lam_rankine/rankine.lay#L1037-L1114), `solveRankineWithPrecomputedFF` calls [`assembleRankineBodyBlocks`](../lam_rankine/rankine.lay#L754-L804), which recomputes all `NB × NB` entries of `sdBB = bodyRigidLidPotF64(...)` on every `Solver.converge` iteration (~16–18×). Under rigid-body `(sink, trim)` motion, the **direct body-to-body terms** `quadSdF64(body(i).cent, body(j), i != j)` and its y-mirror `quadSdF64(body(i).cent, reflectRankineY(body(j)), true)` are **100% invariant** — ONLY the z-mirror `reflectRankineZ(p, twoSurfZ)` depends on `(sink, trim)`! Because the direct terms contain **nearly 100% of the near-field (`rho < 4.5`) exact Katz-Plotkin pairs** (while the z-mirror is separated by `2*|z|` and is mostly far-field!), precomputing `sdBBDirect` once outside `Solver.converge` eliminates **~50%–70% of all `sdBB` `W_dyn` in `r5`**!
  2. **Planar free-surface panels compute canceling shared interior diagonals (`33%` wasted `fastLn` + `sqrt`)**: [`triSrcPlanarDxF64`](../lam_rankine/rankine.lay#L498-L514) splits every strictly planar `FSPanel` (`z = surfaceZ`) into two triangles `(p0, p1, p2)` and `(p0, p2, p3)`, evaluating `6` edges (`6` `fastLn`, `6` `sqrt`) instead of the `4` perimeter edges (`p0->p1->p2->p3->p0`). The interior diagonal `(p0, p2)` cancels identically (`mE_1 = -mE_2`, `dE_1 = -dE_2`) — replacing with a 4-edge planar quad loop cuts near-field `NF×NF` and `NB×NF` compute by **`~33%`**.
  3. **Static-stiffness `0.7`-damped fixed point in `r5` takes ~16–18 iterations**: [`r5_rankine_equilibrium`](../lam_rankine/rankine.lay#L1094-L1113) ignores hydrodynamic added stiffness (`dF_z/dsink`, `dM_y/dtrim`), requiring ~16–18 full `M × M` BEM assemblies + LU solves; a 2-DOF Broyden/secant update can halve iterations (`~16 -> 6–8`, cutting `r5` dispatches from `262 -> ~100`).
  4. **Extra `aBB` buffer copy in `r4_rankine_fs_loads`**: Line [1029](../lam_rankine/rankine.lay#L1029) copies `sdBB.im` into a separate `NB × NB` buffer `aBB` for `Solver.luSolve(aBB, rhsBB)`.
* **Recommendations**:
  - Hoist rigid-body-invariant `sdBBDirect` (direct + y-mirror body-to-body `quadSdF64`) outside `Solver.converge` in `r5_rankine_equilibrium` (computing only the z-mirror inside the loop).
  - Replace 2-triangle `triSrcPlanarDxF64` with a direct 4-edge planar quad source integral (eliminating 2 canceling `fastLn` + 2 duplicate vertex `sqrt`s per near-field FS pair).
  - Upgrade `r5`'s 2-DOF fixed-point update to secant/Broyden to cut attitude iterations ~2×.

---

#### 4. `stdlib/sdf_foil.{lam,lay}`: Uniform-Section Hoisting, F32 Newton Tolerance Floor, & Gradient-Computing Hull Lookup (`W_dyn_total = 586,412`)
* **Evidence from `lam stats`**:
  - `h105_craft_sample_f64`: `157,915` `W_dyn`; `h105_band_area_f64`: `111,579`; `h105_foil3d_sample_f64`: `93,226`; `h105_sdf2_f64`: `92,519` (`15,763` F32); `h105_craft_chi_f32`: `17,731`.
  - Also directly drives `if0_sdf_two_level_craft_geom` (`978k`), `u0`/`les0_sdf_two_level_craft_geom` (`14.6k`), and `sk0_sdf_two_level_craft` (`9.5k`).
* **Root Causes**:
  1. **Value-only craft views still compute and discard full 3D hull gradients**: [`sampleTwoLevelCraftChiView`](../stdlib/sdf_foil.lay#L338), [`sampleTwoLevelCraftChiViewPrimal`](../stdlib/sdf_foil.lay#L392), and [`sampleTwoLevelCraftPhiViewPrimal`](../stdlib/sdf_foil.lay#L441) all call `sampleTwoLevelPoints(...).map { s => s.phi }` instead of value-only `sampleTwoLevelPhiView`.
  2. **Per-point recomputation of span-invariant section coeffs, TE metadata, and all 8 seed points**: In [`h105Foil3dEvalBody` / `h105Foil3dPhiBody` / `*Primal`](../stdlib/sdf_foil.lam#L782-L869), [`h105SpanSection`](../stdlib/sdf_foil.lam#L655-L672) calls `h105Resolve(secS)` (`tanOf` × 2, `sqrt` × 3, `div` × 5), [`h105TeMeta`](../stdlib/sdf_foil.lam#L428-L459) (`sqrt` × 3, `div` × 6), and [`h105Seeds`](../stdlib/sdf_foil.lam#L383-L395) (**`8` full `h105PointVal` evaluations** = 16 `sqrt`s + 24 divs!) **per query point**! When `dThickTip == 0 && dCambTip == 0` (uniform section across span — the common case for Hummingbird T-foil & strut), `coeffs`, `tePack`, AND all 8 seed positions `Arr[Complex[T], 8]` are **100% constant across all `N` query points**! Hoisting them outside `pts.map` turns `h105Seeds` into 8 simple `(q - seed_k).normSq` checks (`0` `sqrt`s, `0` divs!).
  3. **F64 early-exit tolerance `1e-12` breaks F32 Newton early-exit**: [`h105FootStep`](../stdlib/sdf_foil.lam#L336) checks `nowDone = done || (uNext - u).abs < 1e-12`. In `F32`, 1 ULP near `u = 0.5` is `6e-8` — `1e-12` is **100,000× tighter than F32 precision**, so F32 Newton never triggers early-exit unless `du == 0.0` exactly, burning all 10 `Jet` steps across all 4 seeds!
  4. **Staged craft CSG still materializes `10` intermediates in `h105_craft_volume_f64`** (`6` dispatches; `sampleTwoLevelCraftChiInLoop` runs `6` dispatches/step unconditionally even for inactive foils).
* **Recommendations**:
  - Replace `sampleTwoLevelPoints(...).map { s => s.phi }` with `sampleTwoLevelPhiView` in all 3 craft view helpers in `stdlib/sdf_foil.lay`.
  - Add a uniform-section fast path (`dThicknessTip == 0 && dCamberTip == 0`) hoisting `(coeffs, tePack, seeds8)` outside `pts.map` (est. **20%–35% `W_dyn` cut** on `h105_foil3d_*`, `h105_craft_*`, `sk0_sdf_two_level_craft`, `u0`/`les0_sdf_two_level_craft_geom`).
  - Use a precision-aware convergence guard in `h105FootStep` (e.g. `1e-6` in F32 / `1e-11` in F64) so converged seeds exit after 3–4 `Jet` steps instead of 10 (**~2× faster F32 H105 queries**).

---

#### 5. `lam_wave_ib/wave_ib.lay`: Unconditional 9-Level Kogge-Stone Vector Passes, Cold-Start Equilibrium, & Duplicate FS Assembly (`16,662` Dispatches/Call, `33.4–35.4 MB` DRAM)
* **Evidence from `lam stats`**:
  - `wave_ib_equilibrium_f64`: **`16,662.0` dispatches/call**, `71` intermediates, **`33.4 MB` DRAM** (`W_dyn = 122,570`).
  - `wave_ib_forces_f64`: **`3,041.5` dispatches/call**, **`117` intermediates**, **`35.4 MB` DRAM** (`W_dyn = 125,326`).
  - `wave_ib_solve_phi_f64`: `1,777.0` dispatches/call, `116` intermediates, `8.53 MB` DRAM (`W_dyn = 84,917`).
* **Root Causes**:
  1. **`waveIbFinishKs9X` still executes ALL 8 vector-doubling dispatches unconditionally**: Although [`waveIbAssembleCutSystem`](../lam_wave_ib/wave_ib.lay#L270-L289) guards `m3..m8` with `if (nx > 8)` and `if (nx > 128)`, [`waveIbFinishKs9X`](../lam_wave_ib/wave_ib.lay#L157-L170) still runs **all 8 `waveIbDoubleVec2D` / `FinalX` dispatches unconditionally** on every FS pass (`4` passes/precond × `2` precond/BiCGSTAB iter)! On typical `nx = 64–128` grids (and `nx = 8–10` tests), levels `v7`/`v8` (or `v4..v8`) read `Halo.Zero` and copy `v` with zero mathematical effect (`16–40` wasted dispatches per BiCGSTAB iteration!).
  2. **`waveIbApplyOpScaled` still materializes `vFs` and `vZmFs` separately**: Lines [308–309](../lam_wave_ib/wave_ib.lay#L308-L309) launch 2 extra dispatches per operator apply even though [`waveIbFsStep1`](../lam_wave_ib/wave_ib.lay#L377-L401) already demonstrated inlining `u(idx - 1)` directly via `fsMap.view` (`-1` dispatch per BiCGSTAB matvec).
  3. **Cold-start `x0 = 0.0` in `wave_ib_equilibrium_f64`**: [`waveIbSolveCoreEq`](../lam_wave_ib/wave_ib.lay#L519-L535) resets `x0 = 0.0` on every outer attitude iteration inside `Solver.converge`, discarding the previous attitude's converged `phi` (already within `10⁻²` on later iterations).
  4. **Duplicate FS coefficient computation in `waveIbAssembleCutSystem`**: Lines [235–266](../lam_wave_ib/wave_ib.lay#L235-L266) recompute `gxi, gyi, gzi, d, id, gxSi, gySi, gzReSi` from scratch on the 2D `fsMap` slice even though the 3D pass directly above already computed `(gxS, gyS, gzS)` on those exact cells!
* **Recommendations**:
  - Add a compact 2-tier host dispatch (`nx <= 128` 7-level vs `nx > 128` 9-level, or `nx <= 16` / `<= 128` / `<= 512`) around `waveIbFinishKs9X` (cuts medium-grid dispatches by `20%–25%` without combinatorial codegen bloat).
  - Inline `v(idx - 1)` in `waveIbApplyOpScaled` (removing `vZmFs`), read `gxS/gyS/gzS` from the 3D pass in `fsMap` assembly, and warm-start `phi` across `wave_ib_equilibrium_f64`'s attitude loop (or add a primal warm-start variant).

---

### Tier 2 — High-Leverage Solver, Wall-Model, & Multi-Dispatch Wins (`1.3×–4×` Speedup Potential)

#### 6. `stdlib/vof.lay`, `lam_interfoam/interfoam.lay`, & `lam_seakeeping/seakeeping.lay`: Unfused Per-Axis VOF/MULES Dispatches (`23` Dispatches in `if5`/`sk5_vof_vel_step`, `5` in `if1a/1b` & `sk1a/1b`)
* **Evidence from `lam stats`**:
  - `if5_vof_vel_step` / `if5_sdf_vof_vel_step` / `sk5_vof_vel_step`: **`23` dispatches/call, `22` intermediates** (`38 KB` / `86 KB` / `107 KB` DRAM — `8.5×–10×` the DRAM traffic of `if2..5` / `sk2..5`!).
  - `if1a/1b_cicsam_*`, `if1a/1b_sdf_cicsam_*`, `sk1a/1b_cicsam_*`: **`5` dispatches/call, `4` intermediates** (`3.6×` the DRAM of `if2..5` / `sk2..5`).
* **Root Causes**:
  1. **Per-axis `(x, y, z)` materialization in 3 separate dispatches everywhere in `stdlib/vof.lay`**:
     - [`mulesLimitersFromEast`](../stdlib/vof.lay#L50-L64) and [`mulesLimitersFromEastVolFrac`](../stdlib/vof.lay#L90-L105) run `ex.toBuf`, `ey.toBuf`, `ez.toBuf` as **3 separate dispatches** (reading the `40–60 B` `grid` buffer 4× + `gsqBuf` 2× per axis = **3× redundant DRAM reads**!).
     - [`mulesDivFromEast`](../stdlib/vof.lay#L138-L162) runs `fxTot.toBuf`, `fyTot.toBuf`, `fzTot.toBuf` as **3 separate dispatches**.
     - [`cicsamMulesDivFrozen`](../stdlib/vof.lay#L214-L237) and [`cicsamMulesDivFrozenVolFrac`](../stdlib/vof.lay#L240-L264) run **`9` dispatches per subcycle** (`gsq` + `exB` + `eyB` + `ezB` + `rLims` + `fxTot` + `fyTot` + `fzTot` + `div` -> `18` dispatches for 2 subcycles!), plus `if5`/`sk5_vof_vel_step` materialize `opPhiX`, `opPhiY`, `opPhiZ` in **3 separate dispatches** (`ifEastOpPhiBuf` / `ifSdfEastOpPhiBuf` / `skEastOpPhiBuf`)!
* **Recommendations**:
  - Fuse `(opPhiX, opPhiY, opPhiZ)` via `.unzipToBuf` (`3 -> 1` dispatch), fuse `(exB, eyB, ezB)` via `.unzipToBuf` (`3 -> 1` dispatch), and fuse `(fxTot, fyTot, fzTot)` via `.unzipToBuf` (`3 -> 1` dispatch) in `stdlib/vof.lay` and `if5`/`sk5_vof_vel_step`.
  - **Impact**: Cuts `if5_vof_vel_step`, `if5_sdf_vof_vel_step`, and `sk5_vof_vel_step` from **`23 -> 13` dispatches (`-43%`)** and cuts `if1a/1b`, `if1a/1b_sdf`, and `sk1a/1b` from **`5 -> 3` dispatches (`-40%`, `-45%` DRAM)** across all three solvers at once!

---

#### 7. `stdlib/turbulence.lam`, `stdlib/lbm.lam`, `lam_urans/urans.lay`, & `lam_les/les.lay`: SDF Spalding/Bouzidi Wall-Model Overhead & Regressions (`4×` Higher `W_dyn`)
* **Evidence from `lam stats`**:
  - `u4_sdf_d3q19_sa_urans_step`: **`W_dyn = 2,038.0`** vs `u4_d3q19_sa_urans_step` **`507.5`** (`4.0×`); `u5_sdf_diagnostics`: **`1,337.3`** vs `75.2` (`17.8×`).
  - `les4_sdf_d3q19_les_step`: **`W_dyn = 1,967.7`** vs `les4_d3q19_les_step` **`454.6`** (`4.3×`); `les5_sdf_diagnostics`: **`1,282.5`** vs `68.3` (`18.8×`).
  - `if2_sdf_mom_sa_predict`: `1,597.1` vs `878.4` (`1.8×`); `if2_sdf_mom_les_predict`: `2,450.2` vs `1,588.5` (`1.54×`); `std20_spalding_wall_law`: `5,686.0`.
* **Root Causes**:
  1. **Direct regression in `les4_sdf_d3q19_les_step` (interior cells, ~98% of grid!)**: Lines [206–209](../lam_les/les.lay#L206-L209) call BOTH `d3q19Moments(fStr)` AND `hrrCollide(fStr, gradU, colCfg)` (which calls `d3q19Moments(fStr)` a **second time**, wasting `~60` `W_dyn` on every interior cell!), even though `les4_d3q19_les_step` (lines 55–57) was already fixed to use `hrrCollideMoments`!
  2. **Eager `select` sponge regression in `les4_sdf` & `u4_sdf`**: Both [`les4_sdf_d3q19_les_step`](../lam_les/les.lay#L211-L216) and [`u4_sdf_d3q19_sa_urans_step`](../lam_urans/urans.lay#L250) evaluate `lerpC19(fCol, eqInf, spongeRate)` (19 FMAs) via eager `select(isSponge, ...)` on **every interior fluid cell** instead of `if (isSponge)`!
  3. **Duplicate 18-link Bouzidi pass with 72 unconditional divisions per wall cell**: [`bouzidiCell19NavierSlip`](../stdlib/lbm.lam#L352-L374) calls `bouzidiCell19Slip` (`18` links × `2` divisions via eager `select(isCut, ...)` = `36` divs) AND THEN calls `bouzidiPairSlipDRho` across all `18` links a **second time** (`36` more divs = **`72` divisions per wall cell**!), even though a typical wall-adjacent cell has only `1–5` cut links (`~75%–90%` of links are fluid-to-fluid with `phiWall > 0`)!
  4. **14 `spaldingYPlusDeriv` calls (`14 exp` + `14 div`) per wall cell in `spaldingLbmWallState`**: [`spaldingSolveUPlusFromRey`](../stdlib/turbulence.lam#L128-L143) (6 Newton steps + 2 `lnPos`) + [`spaldingWallLawWith`](../stdlib/turbulence.lam#L169-L179) (+1 extra `spaldingYPlusDeriv`) + [`spaldingUPlusWith`](../stdlib/turbulence.lam#L147-L157) (6 Newton steps + 1 `lnPos`) + [`spaldingLbmWallState`](../stdlib/turbulence.lam#L191-L209) (+1 extra `spaldingYPlusDeriv`) executes **`14` `exp` calls, `3` `lnPos` calls (`18` `sqrt`s + `3` `exp`s!), and `14` divisions per wall cell**! And [`spaldingYPlusDeriv`](../stdlib/turbulence.lam#L107-L124) computes `ku.exp` unconditionally even when `ku < 0.1` (`select(small, ...)` instead of `if (small)`).
* **Recommendations**:
  - Fix the two immediate regressions in `les4_sdf_d3q19_les_step` (`hrrCollideMoments`) and `les4_sdf`/`u4_sdf` (`if (isSponge)`) (**`-15%–20%` ALU on 98% of the grid for free!**).
  - Fuse `bouzidiCell19NavierSlip` into a single pass returning `(fPair, dRho)` and guard cut links with `if (phiC > 0.0 && phiWall <= 0.0)` (**`-80%` Bouzidi divisions**).
  - Guard `if (small)` in `spaldingYPlusDeriv`, return `(uPlus, yPlus, excess)` from Newton to drop the 2 extra evaluations, and add an early-exit / 4-step F32 Newton budget (**`-40%–55%` Spalding ALU** across `urans`, `les`, and `interfoam`).

---

#### 8. `lam_hydro/hydrostatics.{lam,lay}`: Remaining `g5`/`g6` Pegasus Redundancy & `m2` Per-Iteration Heel Rotation (`W_dyn_total = 606,209`)
* **Evidence from `lam stats`**:
  - `g5_batch_2dof_eq`: `W_dyn = 279,879.4`; `g6_free_trim_stability`: `W_dyn = 275,466.2` (`8` dispatches, `2` intermediates).
  - `m2_hull_equilibrium`: `W_dyn = 41,981.7`, **`73.7` dispatches/call**, `29.5 KB` DRAM.
* **Root Causes**:
  1. **Duplicate final `solveZwl` + `pitchedHullHydro` in `equilibrium2DofArr`**: Lines [396–400](../lam_hydro/hydrostatics.lam#L396-L400) re-run `solveZwlPitchedRotArr` and `pitchedHullHydroRotArrFast` at `thetaEq = fin.b` even though `thetaTrimErrRotArr` already computed them at `fin.b` during the winning Pegasus step (~8–10% of `g5`/`g6`), and each inner `solveZwlPitchedRotArr` scans all 72 vertices cold via `hullZBoundsPitchedRotArr`.
  2. **Extra `curve.toBuf` dispatch in `g6_free_trim_stability`**: Line [171](../lam_hydro/hydrostatics.lay#L171) materializes `curve: Buf[Complex[F64], H]` when `heels.view` and `eqPts.view` can shift directly (`8 -> 7` dispatches, `-1` intermediate).
  3. **Per-iteration heel rotation & slow fixed-point convergence in `m2_hull_equilibrium`**: [`integratePitchedHullAwpCs`](../lam_hydro/hydrostatics.lay#L63-L79) calls `rotateStationByCs(st, csPhi)` on **every iteration** (~22× inside `Solver.converge`, plus `span`, `polish`, and `cbEq` = ~25× redundant rotations of all `8*S` vertices!). And heuristic `iLEst = 0.16 * awpN * L^2` + `0.7` damping still takes ~22 iterations (`~66` dispatches) instead of ~6–8 with exact `(x_cf, I_L)` or 2-DOF secant/Broyden.
* **Recommendations**:
  - Hoist `hullRot = hull.map { st => rotateStationByCs(st, csPhi) }` once before `Solver.converge` in `m2_hull_equilibrium` and test exact-`wpMoms` or 2-DOF secant steps on the current `7913a27` compiler (`73.7 -> ~25` dispatches).
  - Return `(err, zwl, vol, cb)` from `thetaTrimErrRotArr` (or carry the winning evaluation in `equilibrium2DofArr`) and eliminate `curve.toBuf` in `g6_free_trim_stability`.

---

#### 9. `lam_seakeeping/seakeeping.lay` (`L_static = 22,236`) & `lam_sdf_brick/sdf_raymarch.lay` (`L_static = 11,925`): Shader Bloat, `sk0_sdf_brick_hull`, & Raymarcher Memory Footprint
* **Evidence from `lam stats`**:
  - `seakeeping.lay`: **`L_static = 22,236.0`** (`438` methods, `19` kernels — largest corpus in the repo by `2×`!). `sk0_sdf_brick_hull`: **`W_dyn = 1,227.0`** vs `sk0_sdf_two_level_hull` **`368.8`** (**`3.3×` slower!**).
  - `sdf_raymarch.lay`: **`L_static = 11,925.5`** (`3` kernels: `render_two_level_sdf` `2,684`, `render_sdf_craft` `1,771`, `render_two_level_craft` `1,329`), `8` full-frame intermediates (`144*N B` = `~298 MB` at 1080p).
* **Root Causes**:
  1. **`sk0_sdf_brick_hull` missed the value-only SDF optimization**: Lines [158–186](../lam_seakeeping/seakeeping.lay#L158-L186) still call full `sdfBrickPrep` + `sdfEvalFromArr27` (computing & discarding full 3D gradients + per-cell `rotT` + `(0 until 27).map` div/mod!) instead of `sampleBrickChiView` / `evalBrickPhiAtOffsetView` (switching cuts `W_dyn` by **`~3×`**!).
  2. **`sdf_raymarch.lay` unaddressed from prior audit**: `render_two_level_sdf` and `render_sdf_craft` still allocate `8` full-resolution intermediate buffers (including passthrough `colSlice` / `voxStage` copies in `mode = 0`), and Stage 1 / Stage 2 inline `(0 until 27).map` with integer `div`/`mod` inside the 144-step sphere-trace loop instead of the unrolled 3×3×3 contraction helper in `stdlib/sdf_brick.lay` (`L_static = 2,684` in a single kernel).
  3. **Monolithic `seakeeping.lay` compilation unit**: Bundling 19 kernels (packed F32 `sk0..sk6` + F64/F32 `@grad` FSI + F64/F32 `@grad` 6-DOF + MG-PCG + H105 foils + two-level bricks) duplicates monomorphized F32/F64 method tables (`438` methods, `L_static = 22,236`), inflating compile times and shader binaries.
* **Recommendations**:
  - Replace the manual brick loop in `sk0_sdf_brick_hull` with `evalBrickPhiAtOffsetView` (`~3×` faster).
  - Factor a shared unrolled 3×3×3 two-level lookup helper in `sdf_raymarch.lay` and bypass unused slice/voxel intermediate buffers in `mode = 0` (`8 -> 2–3` full-frame buffers).
  - Consider splitting `seakeeping.lay` into forward packed (`sk0..sk6`) vs differentiable cut-cell FSI/6-DOF (`sk_evolve_*` / `sk_step_*`) corpora.

---

### Tier 3 — Remaining Cleanups & `stdlib` Micro-Optimizations

1. **`lam_vof/vof3d.{lam,lay}` (unaddressed from prior audit)**:
   - [`vof1_mules_limiters`](../lam_vof/vof3d.lay#L66-L88) (`W_dyn = 844.7`) and [`vof2_mules_advance`](../lam_vof/vof3d.lay#L90-L120) (`W_dyn = 838.8`) still evaluate BOTH `computeAxisEastFlux` and `computeAxisWestFlux` (`6` flux evaluations + `6` `cos` calls per cell instead of `3` East fluxes shifted West + `1` `cos`), and [`vofEastFluxes`](../lam_vof/vof3d.lam#L9-L51) still performs a `sqrt` and `td / cfl` division instead of using `stdlib.vof.cicsamFaceFlux`. Fixing cuts `vof1/2` `W_dyn` by **`~2×`**.
2. **`stdlib/vec.lam` (`Vec3./`, `Complex./`) & `stdlib/core.lam` (`Float.lnPos`, `atan2Of`)**:
   - [`Vec3./`](../stdlib/vec.lam#L40) (`Vec3(x / s, y / s, z / s)`) and [`Complex./`](../stdlib/vec.lam#L11) (`Complex(re / s, im / s)`) still perform 3 and 2 scalar divisions instead of `val inv = 1.0 / s` reciprocal multiplies.
   - [`Float.lnPos`](../stdlib/core.lam#L34-L48) now uses **6** chained `sqrt`s + 7-term `atanhHorner` + `exp` (bumped from 5 to 6 `sqrt`s in PR #55 for F64 accuracy), and [`atan2Of`](../stdlib/core.lam#L69-L97) (`cost = 110.60`) uses 3 half-angle `sqrt`s + 8-term Taylor — both still run full F64 depth in F32 kernels (`lam_froude`, `froude_stage1`, `interfoam`, `urans`, `les`, `sdf_raymarch`) where 3 `sqrt`s + 4-term `atanh` / 2 half-angle `sqrt`s + 4-term Taylor achieve `< 1 ULP` at **`~40%–50%` lower `W_dyn`**.
3. **`lam_ad/kochin_ad.lay` & `lam_froude/froude_stage1.lam`**:
   - [`ad2_mesh_vertex_grad`](../lam_ad/kochin_ad.lay#L111-L125) (`W_dyn = 58,002`) still runs `panelPrep` twice (once for `prepped`, once inside `panelPrep.vjp`).
   - [`froude_stage1.lam:quadSdDual2`](../lam_froude/froude_stage1.lam#L280-L300) (`bodyDual3NearPairs` `W_dyn = 4,451`) evaluates both near-field triangles unconditionally even if `rho >= 6.5` (unlike `froude.lay:quad1ImgFlat`), and both `triSdDual2` and `triSdF32` recompute shared quad vertices `p0`/`p2` (`ua`, `uc`, `ra`, `rc`) twice per quad.

---

## 3. Summary Priority Matrix

| Priority | Target Files | Primary Bottleneck (`lam stats`) | Optimization | Expected Impact |
|---|---|---|---|---|
| **P0** | [`lam_interfoam/interfoam.lay`](../lam_interfoam/interfoam.lay) | `if0_sdf_two_level_craft_geom` **`W_dyn=978k`**, `99` disp, `491 KB` | Narrow-band `|phi| <= 1.15*dx` skip + inline/chunk 83 sub-samples; value-only hull lookup | **20×–50× lower `W_dyn` & DRAM**, `99 -> ~15` disp |
| **P0** | [`stdlib/cutcell.lay`](../stdlib/cutcell.lay), [`lam_seakeeping/seakeeping.lay`](../lam_seakeeping/seakeeping.lay), [`lam_interfoam/interfoam.lay`](../lam_interfoam/interfoam.lay) | `sk_evolve_fsi` `1,042` disp; `sk4_pcg` `241` disp (`1.3 MB`); `if4_pcg` `154` disp | Single-dispatch `mgL0` matvec (drop `vm`); guard closed-domain pin behind `if (totalExt <= 1e-12)`; guard `cAlphaSmooth == 0`; `seaEnable == 0` Stokes fast-path | **30%–50% fewer PCG/FSI dispatches & DRAM** |
| **P0** | [`stdlib/vof.lay`](../stdlib/vof.lay), [`lam_interfoam/interfoam.lay`](../lam_interfoam/interfoam.lay), [`lam_seakeeping/seakeeping.lay`](../lam_seakeeping/seakeeping.lay) | `if5`/`sk5_vof_vel_step` `23` disp (`22` intermed.); `if1a/1b` & `sk1a/1b` `5` disp | Fuse `(opPhiX/Y/Z)`, `(exB/eyB/ezB)`, `(fxTot/fyTot/fzTot)` with `.unzipToBuf` | **`23 -> 13` disp (`-43%`)** in `vof_vel_step`, **`5 -> 3` (`-40%`)** in `1a/1b` |
| **P0** | [`lam_rankine/rankine.lay`](../lam_rankine/rankine.lay) | `#1` `W_dyn=2.39M`; `r5` `1.92M`, `262` disp/call | Hoist rigid-body-invariant `sdBBDirect` out of `r5` loop; 4-edge planar `quadSrcPlanarDx`; 2-DOF secant/Broyden | **2×–4× faster `r5` equilibrium**, `-33%` near-field FS math |
| **P1** | [`stdlib/sdf_foil.lam`](../stdlib/sdf_foil.lam), [`.lay`](../stdlib/sdf_foil.lay) | `W_dyn=586k`; drives `if0`/`sk0`/`u0`/`les0` craft kernels | Switch `sampleTwoLevelCraft*View*` to `sampleTwoLevelPhiView`; hoist uniform `(coeffs, tePack, seeds8)`; F32 Newton tol `1e-6` | **~2× faster F32 foil & craft sampling** |
| **P1** | [`stdlib/turbulence.lam`](../stdlib/turbulence.lam), [`stdlib/lbm.lam`](../stdlib/lbm.lam), [`lam_les/les.lay`](../lam_les/les.lay), [`lam_urans/urans.lay`](../lam_urans/urans.lay) | `u4_sdf` `2,038` vs `508`; `les4_sdf` `1,968` vs `455` | Fix `les4_sdf` duplicate `d3q19Moments` + `if (isSponge)` regressions; fuse/guard 18-link Bouzidi (`-80%` divs); guard & trim Spalding Newton (`14 -> 4–6` exp) | **-15%–20% interior LBM ALU**, **~2×–3× faster wall cells** |
| **P1** | [`lam_wave_ib/wave_ib.lay`](../lam_wave_ib/wave_ib.lay) | `wave_ib_equilibrium` `16,662` disp (`33.4 MB`); `forces` `3,042` disp (`35.4 MB`) | Tiered `waveIbFinishKs9X` depth (`nx <= 128` vs `512`); inline `vZmFs` in `waveIbApplyOpScaled`; warm-start `phi` in equilibrium | **25%–50% fewer dispatches** & faster equilibrium |
| **P1** | [`lam_hydro/hydrostatics.lam`](../lam_hydro/hydrostatics.lam), [`.lay`](../lam_hydro/hydrostatics.lay) | `g5`/`g6` `~280k` `W_dyn`; `m2` `73.7` disp/call | Hoist `hullRot` out of `m2` loop + exact-`wpMoms`/secant step; avoid duplicate final `solveZwl` in `g5`/`g6`; drop `curve.toBuf` | **~2×–3× fewer dispatches in `m2`**, `-10%` in `g5`/`g6` |
| **P2** | [`lam_seakeeping/seakeeping.lay`](../lam_seakeeping/seakeeping.lay), [`lam_sdf_brick/sdf_raymarch.lay`](../lam_sdf_brick/sdf_raymarch.lay) | `seakeeping` `L_stat=22.2k`; `sk0_sdf_brick_hull` `1,227`; `raymarch` `L_stat=11.9k`, `144*N B` | Use `evalBrickPhiAtOffsetView` in `sk0_sdf_brick_hull`; bypass unused raymarch stages in `mode=0` & share unrolled lookup helper | **~3× faster `sk0_sdf_brick_hull`**, **`~3×` lower raymarch VRAM** |
| **P2** | [`lam_vof/vof3d.lay`](../lam_vof/vof3d.lay), [`stdlib/vec.lam`](../stdlib/vec.lam), [`stdlib/core.lam`](../stdlib/core.lam) | `vof1/2` `845`/`839`; `Vec3./` 3 divs; F64 `lnPos`/`atan2Of` in F32 | East-only shift + `stdlib.vof.cicsamFaceFlux` in `vof3d`; reciprocal mul in `Vec3./` & `Complex./`; F32 `lnPos`/`atan2Of` fast-paths | **~2× faster `vof1/2`**, repo-wide div & SFU savings |
