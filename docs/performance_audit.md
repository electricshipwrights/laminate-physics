# Laminate Physics — `lam stats` Repository-Wide Performance Audit

This audit ran `lam stats -corpus <file>.lay [-problems <file>.json]` across all **16 `.lay` corpora** (**103 kernels**) in `laminate-physics`, analyzing:
- **Static Cost Ledger** (`L_compute`, `L_plumbing`, `L_static`, helper method sizes)
- **Dynamic Op Cost** (`W_dyn` hardware-aligned ops per primary work item)
- **`.lay` Stage & Memory Ledger** (`max_dispatches`, `dispatches/call`, intermediate buffer allocations, DRAM read/write bytes, peak scratch RAM)

---

## 1. Repository-Wide `lam stats` Baseline

| Corpus Module | Kernels | Methods | `L_compute` | `L_plumbing` | `L_static` | `W_dyn_total` | Notable Stage / Memory Pressure |
|---|---:|---:|---:|---:|---:|---:|---|
| [`lam_hydro/hydrostatics.lay`](../lam_hydro/hydrostatics.lay) | 8 | 69 | 1,305.0 | 113.0 | 1,418.0 | **6,968,651.6** | `g5`/`g6` nested 12×12 Pegasus (`~3.4M` `W_dyn` each); `m2` `191` disp/call |
| [`lam_rankine/rankine.lay`](../lam_rankine/rankine.lay) | 5 | 75 | 1,991.0 | 133.6 | 2,124.6 | **4,385,821.7** | `r5` `600` disp/call, `20` intermediates, `478 KB` DRAM (`W_dyn = 3.91M`) |
| [`lam_sdf_foil/sdf_foil_test.lay`](../lam_sdf_foil/sdf_foil_test.lay) | 9 | 158 | 5,161.0 | 420.1 | 5,581.1 | **2,062,922.4** | `h105_sdf2_f64` = `350,537` `W_dyn`/pt (`58,654` F32); `h105_craft_volume` `10` intermed. |
| [`lam_wave_ib/wave_ib.lay`](../lam_wave_ib/wave_ib.lay) | 4 | 78 | 2,842.5 | 283.0 | 3,125.5 | **310,715.8** | `wave_ib_equilibrium_f64`: **18,560 disp/call**, `37.9 MB` DRAM, `72`–`122` intermed. |
| [`lam_ad/kochin_ad.lay`](../lam_ad/kochin_ad.lay) | 6 | 62 | 983.5 | 98.9 | 1,082.4 | **140,435.2** | `ad2_mesh_vertex_grad` `73,194` `W_dyn`; `kochinMeshRw` `10` disp, `6` intermed. |
| [`lam_froude/froude.lay`](../lam_froude/froude.lay) | 12 | 88 | 1,204.5 | 106.4 | 1,310.9 | **92,088.8** | `f5_katz_plotkin_4img_jac` `36,826` `W_dyn`; `quad1Img` AD = `14,676` lines |
| [`lam_kochin/kochin.lay`](../lam_kochin/kochin.lay) | 5 | 47 | 633.5 | 61.3 | 694.8 | **46,484.8** | `k4` `9` disp (`5` intermed.); `k3` `6` disp (`3` intermed.) |
| [`lam_sdf_brick/sdf_brick_test.lay`](../lam_sdf_brick/sdf_brick_test.lay) | 9 | 102 | 3,328.5 | 330.9 | 3,659.3 | **24,964.1** | `two_level_sample_f64` `4,048` `W_dyn`; `craft_csg_phi_f64` `9,966` `W_dyn` |
| [`lam_seakeeping/seakeeping.lay`](../lam_seakeeping/seakeeping.lay) | 12 | 146 | 5,611.5 | 537.3 | 6,148.8 | **14,088.7** | `sk_evolve_two_level_fsi_f64`: **441 disp/call**, **76 intermediates**, `L_stat=1461` |
| [`lam_froude/froude_stage1.lay`](../lam_froude/froude_stage1.lay) | 6 | 94 | 1,664.0 | 141.3 | 1,805.3 | **12,206.6** | `bodyDual3NearPairs` `4,614` `W_dyn`, `wakeDual3_4Img` `4,230` `W_dyn` |
| [`stdlib/tests.lay`](../stdlib/tests.lay) | 8 | 142 | 2,717.5 | 189.5 | 2,907.0 | **8,964.4** | Unit test harness for stdlib |
| [`lam_interfoam/interfoam.lay`](../lam_interfoam/interfoam.lay) | 8 | 72 | 1,388.0 | 154.2 | 1,542.2 | **3,327.4** | `if1a`/`if1b` `5` disp/call & `4` intermed. each (`14.6 KB` vs `3.8 KB` for `if2..5`) |
| [`lam_vof/vof3d.lay`](../lam_vof/vof3d.lay) | 3 | 61 | 2,242.5 | 224.1 | 2,466.6 | **2,312.6** | `vof1`/`vof2` `~840` `W_dyn` (`2×` `interfoam`'s CICSAM); `vof3` `15` disp, `10` intermed. |
| [`lam_les/les.lay`](../lam_les/les.lay) | 5 | 58 | 753.0 | 89.9 | 842.9 | **1,654.6** | `les4` `1` disp, `0` intermed., `W_dyn = 668.5` (redundant `d3q19Moments` + `WALE`/`Vreman`) |
| [`lam_urans/urans.lay`](../lam_urans/urans.lay) | 5 | 51 | 761.5 | 85.4 | 846.9 | **1,140.9** | `u4` `1` disp, `0` intermed., `W_dyn = 519.5` (redundant `d3q19Moments`) |
| [`lam_sdf_brick/sdf_raymarch.lay`](../lam_sdf_brick/sdf_raymarch.lay) | 2 | 115 | 7,835.0 | 582.2 | **8,417.2** | *(no problems.json)* | `max_dispatches=6`, `8` full-frame intermediates (`144*N B`), `L_stat = 2684 + 1771` |

---

## 2. Prioritized Performance Improvements

### Tier 1 — High-Impact Algorithmic & Compute Bottlenecks (`2×–10×` Speedup Potential)

#### 1. `stdlib/sdf_foil.lam`: Redundant Jet & Point Evaluations in H105 Analytic SDF (`W_dyn = 350,537` F64 / `58,654` F32 per point)
* **Evidence from `lam stats`**: `h105_sdf2_f64` costs **`350,537` ops/point** (`58,654` in F32), and `h105_craft_sample_f64` costs **`555,806` ops/point**.
* **Root Causes**:
  1. **Full 2nd-order `Jet(v, d, dd)` evaluated when only position `P(u)` is needed**: [`h105DistSq`](../stdlib/sdf_foil.lam#L202-L205) calls `h105Point(c, jetVar(u))` — computing all first and second derivatives (`Jet` arithmetic is `~5×–6×` scalar cost) just to read `(x.v, z.v)`! It is called `8` times in `h105Seeds` and **`8` more times** in the 4 `nearerFoot` calls (`nearerFoot` evaluates `h105DistSq` on both arguments, re-evaluating the winning foot `2–3×`!).
  2. **Repeated `h105Point` inside `h105Foot` + `nearerFoot` + `h105FootResidual` + `h105Classify`**: Each call to `h105Sdf2` runs `4 × 10 = 40` Newton steps (`h105FootStep`) + `8` seed evals + `8` `nearerFoot` evals + `2` TE evals + `1` residual + `1` classify = **`60` full `Jet` curve evaluations per query point**.
  3. **Both piecewise branches (`ycL/ycR`, `yL/yR`) computed eagerly** inside [`h105Camber`](../stdlib/sdf_foil.lam#L121-L148) and [`h105SignedHalfThickness`](../stdlib/sdf_foil.lam#L151-L176) using `jetSelect` (`cost = 161.00`), and Bernstein bases expand `o4, o5, o6, e4, e5` instead of Horner form in `eta` / `om`.
  4. **In 3D (`h105Foil3dEvalBody` / `h105Foil3dPhiBody`)**: [`h105Resolve(secS)`](../stdlib/sdf_foil.lam#L406) (including `sin`/`cos`/`sqrt` for `tanOf`, `cosLE`, `b0`) runs **per query point** even when `dThickTip == 0 && dCambTip == 0` (uniform section across span, the common case).
  5. **Staged CSG intermediate bloat**: [`sampleTwoLevelCraftChi`](../stdlib/sdf_foil.lay#L334-L348) creates **`10` intermediate `f64[N]` buffers** (`6` dispatches for `h105_craft_volume_f64`) because each of the 4 `composeFoilCsgStage` calls materializes a full `Buf[T, N]` even before the final `sdfSmoothstepChi` map.
* **Recommendations**:
  - Add a scalar-only `h105PointVal(c, u)` (no `d`/`dd`) for `h105Seeds` and distance comparisons, and have `h105Foot` return `(u, distSq)` directly so `nearerFoot` does `0` extra curve evaluations (**eliminates `16` full `Jet` evaluations = ~25% of `W_dyn` immediately**).
  - Switch `h105Camber` / `h105SignedHalfThickness` piecewise LE/TE modifiers from eager `jetSelect` to `if (eta.v <= HEtaC0) ... else ...` (lazy conditional) and evaluate Bernstein polynomials via Horner's method in `t = eta / om` or nested `om`.
  - Add a first-order-only `h105PointValDeriv` for `h105FootResidual` and `h105Classify` (neither uses `.dd`).
  - Hoist `h105Resolve(foil.section)` outside `pts.map` when `dThicknessTip == 0 && dCamberTip == 0`, and check whether `FoilNewtonSteps` can use an early-exit `if (f.abs < tol)` guard inside `h105FootStep` to cut average Newton iterations from `10` to `3–4` on converged points.

---

#### 2. `lam_hydro/hydrostatics.lam` & `hydrostatics.lay`: `3.47M` `W_dyn` in 2-DOF Sweeps & `191` Dispatches/Call in `m2_hull_equilibrium`
* **Evidence from `lam stats`**:
  - `g5_batch_2dof_eq`: **`W_dyn = 3,472,190.5`**; `g6_free_trim_stability`: **`W_dyn = 3,343,760.3`** (`12` dispatches).
  - `m2_hull_equilibrium`: **`W_dyn = 120,216.2`**, **`191.0` dispatches/call**, `41,972 B` DRAM for a tiny 2–3 station test (`~63` fixed-point iterations × `3` dispatches per `integratePitchedHull`!).
* **Root Causes**:
  1. **Nested `12 × 12` Pegasus calls `pitchedHullHydroArr` `~239` times per heel angle**: In [`equilibrium2DofArr`](../lam_hydro/hydrostatics.lam#L156-L173), the outer 12-step Pegasus loop calls `thetaTrimErrArr` 14 times (`fLo`, `fHi`, + 12 steps) + 1 final `solveZwlPitchedArr` = `15` inner 12-step Pegasus solves (`15 × 15 = 225` hull integrations + `15` calls to `hullZBoundsPitchedArr`).
  2. **Trigonometric & rotation work repeated inside every inner loop**: [`sectionHydroPoly`](../lam_hydro/hydrostatics.lam#L32-L42) recomputes `phi.cis` and rotates all `9 × 8 = 72` polygon vertices by `phi` **every single station of every single inner Pegasus iteration** — roughly **`~2,150` redundant `F64` `sin`/`cos` calls** (`28` `W_dyn` each!) and `~17,000` redundant vertex rotations per heel angle, even though `phi` is completely constant throughout `solveZwlPitchedArr` and `equilibrium2DofArr`!
  3. **In `solveZwlPitchedArr`**: `pitchedHullHydroArr` computes full 3D `(vol, cb.x, cb.y, cb.z)` (including `my`, `mz`, and `worldCb`), then immediately discards `cb` (`._1`) on all 14 inner steps.
  4. **In `m2_hull_equilibrium`**: Fixed-point relaxation uses a conservative upper-bound stiffness (`awpScale = 2*halfBeam*L`, `iLScale = 0.14*awpScale*L^2`, damping `0.5`), taking **`~63` iterations (`191` GPU dispatches)** instead of `5–8` iterations of secant/Broyden or exact waterplane stiffness (`A_wp`, `I_L`, `x_cf`, which `lam_hydro` already computes in `m1_hull_hydro_bml`!). Also, `m2_hull_equilibrium` runs `integratePitchedHull` one extra time after `Solver.converge` just to recover `cbEq.y`.
  5. **In `g6_free_trim_stability`**: `12` dispatches from 5 separate `fold`/`sum` reductions (`trim0`, `maxGz`, `maxHeel`, `avs`, `dynArea`) + materializing `curve` (`Complex[H]`) when `heels.zip(eqPts)` is already a `View`.
* **Recommendations**:
  - **Pre-rotate the hull stations by `phi` once** before entering `solveZwlPitchedArr` / `equilibrium2DofArr` (and pass `csPhi` or pre-rotated `hullRot` into `sectionHydroPoly`). Eliminates `> 99%` of `phi.cis` and vertex rotations in `g3`, `g5`, `g6`, and `m2` (est. **`2×–3×` speedup** on `g3`/`g5`/`g6`).
  - Add a **volume-only** `sectionAreaPoly` / `pitchedHullVolArr` for the inner `solveZwlPitchedArr` loop (skips `my`, `mz`, `mom3` accumulation, and `worldCb` projection — cuts inner loop ALU by `~45%`), and return `(zwl, vol, cb)` from `solveZwlPitchedArr` so `thetaTrimErrArr` does not call `pitchedHullHydroArr` a second time at `zwl`!
  - In [`m2_hull_equilibrium`](../lam_hydro/hydrostatics.lay#L172-L196): compute exact `(A_wp, M_x, I_L)` in the same pass as `(vol, cb)` (or hoist pre-rotated stations outside `Solver.converge`) to replace the `0.5`-damped bounding-box fixed point with a Newton/quasi-Newton step using actual `(A_wp, x_cf, I_L)` — cutting `Solver.converge` from `~63` iterations (`191` dispatches) to `~6–10` iterations (`~20–30` dispatches, **`6×–8×` fewer GPU dispatches**).

---

#### 3. `lam_rankine/rankine.lay`: Redundant Rigid-Lid Solve, Eager Mirror Evaluation, & `600` Dispatches in `r5_rankine_equilibrium`
* **Evidence from `lam stats`**:
  - `r3_rankine_fs_solve`: `W_dyn = 195,003`, `21` dispatches, `14` intermediates (`NB×NB`, `NF×NB`, `NF×NF`, `M×M`).
  - `r4_rankine_fs_loads`: `W_dyn = 266,802`, `28` dispatches, `18` intermediates.
  - `r5_rankine_equilibrium`: **`W_dyn = 3,906,272`**, **`600` dispatches/call**, `20` intermediates, `478 KB` DRAM (`~19` outer attitude iterations).
* **Root Causes**:
  1. **Eager evaluation of ALL 4 mirror images even when `ySym == false` AND eager near-field exact Katz-Plotkin even in the far field**:
     - [`bodyRigidLidPotF64`](../lam_rankine/rankine.lay#L168-L173), [`fsSourcePotF64`](../lam_rankine/rankine.lay#L175-L180), [`bodyOnFSDxF64`](../lam_rankine/rankine.lay#L287-L291), and [`fsSourceDxF64`](../lam_rankine/rankine.lay#L293-L298) all use `select(ySym, ...)` instead of `if (ySym) ... else ...` — **doubling `W_dyn`** whenever `ySym == false`.
     - [`quadSdF64`](../lam_rankine/rankine.lay#L140-L152), [`quadSdDxF64`](../lam_rankine/rankine.lay#L238-L263), and [`quadSrcPlanarDxF64`](../lam_rankine/rankine.lay#L279-L285) evaluate the **full 2-triangle exact Katz-Plotkin (`6` `lnPos` + `2` `atan2Of` in F64!)** unconditionally for *every* panel pair, even when `rho >= 6.5` (`wFar == 1.0`, `~90%+` of all `O(N^2)` matrix entries!). Note that `froude_stage1` already avoids this and achieves `10×–15×` lower `W_dyn` (`115` vs `1,557` per far vs near pair).
  2. **Redundant `phiX` (`NF × NF`) recomputation inside `r5_rankine_equilibrium`**: In [`r5_rankine_equilibrium`](../lam_rankine/rankine.lay#L618-L678), the free-surface mesh `fs` and `dawson` **never move** across the ~19 `Solver.converge` attitude iterations! Yet `solveRankineCore` recomputes the entire `NF × NF` matrix `phiX` (`fs.tabulate2d(fs)`) and the `FF` block of `aCoupled` on **every single iteration**!
  3. **Unnecessary rigid-lid LU solve (`muRL`) in `r3_rankine_fs_solve` and `r5_rankine_equilibrium`**:
     - `r3_rankine_fs_solve` computes `muRL = Solver.luSolve(aBB, rhsBB)` inside `solveRankineCore` and immediately discards it (`val (mu, _, sigmaFS, zetaFS) = ...`).
     - `r5_rankine_equilibrium` computes `muRL` + `rlSum` (an entire `NB×NB` LU factorization + load integration) on every attitude iteration, even though `r5` only uses `loads.fZDyn` and `loads.mYDyn` (neither of which depends on `muRL` or `wlSegs`/`fXLip`!).
  4. **Extra `aBB` copy dispatch**: `sdBB` (`Complex[NB*NB]`) is materialized, then `aBB = bIdx.tabulate2d(bIdx) { (i, j) => sdBB(i, j).im }` copies its imaginary part into a second `NB×NB` buffer just for `luSolve`.
  5. **In `aCoupled` assembly (`M × M`)**: [`solveRankineCore`](../lam_rankine/rankine.lay#L451-L478) uses `select(isRB, select(isCB, valBB, valBF), select(isCB, valFB, valFF))`, eagerly performing **12 random 2D gathers** (`6` from `dxBF`, `6` from `phiX`) + `aBB` + `aBF` on **every thread** (even `BB` and `BF` threads that only need 1 load!). Using `if (isRB) { if (isCB) ... else ... } else { if (isCB) ... else ... }` eliminates `12` wasted DRAM reads per `BB`/`BF` entry and `6` per `FB`/`FF` entry.
* **Recommendations**:
  - Add an `if (rho >= 6.5)` fast-path returning `(bFar, cFar)` / `(dbFar, dcFar)` in `quadSdF64`, `quadSdDxF64`, and `quadSrcPlanarDxF64` (exact bit-for-bit match since `wFar == 1.0` and `dwFar == 0.0` for `rho >= 6.5`!). **Expected `5×–10×` `W_dyn` reduction on real meshes.**
  - Hoist `phiX` (`NF × NF`) and `valFF` out of `Solver.converge` in `r5_rankine_equilibrium`, and skip `muRL` / `rlSum` / `fXLip` in `r3` and `r5`.
  - Replace eager `select` with lazy `if` for `ySym` reflections and for the 4 quadrants of `aCoupled`.

---

#### 4. `lam_wave_ib/wave_ib.lay`: `18,560` Dispatches/Call, `37.9 MB` DRAM, and `72–122` Intermediate Buffers
* **Evidence from `lam stats`**:
  - `wave_ib_forces_f64`: `max_dispatches = 124`, **`1,910.5` dyn dispatches/call**, **`122` intermediate buffers**, `8.88 MB` DRAM (`256`-cell test!).
  - `wave_ib_equilibrium_f64`: **`18,560` dyn dispatches/call**, **`37.9 MB` DRAM** on a `256`-cell test!
* **Root Causes**:
  1. **Fixed 9-level Kogge-Stone (`nx <= 512`) executes all 9 stages unconditionally**: [`waveIbAssembleCutSystem`](../lam_wave_ib/wave_ib.lay#L211-L224) allocates and computes `m0..m8` (`9` `Mat3[Vec3[F64]][NF]` buffers = `648*NF` bytes), and every call to [`waveIbSolveFs1DZero`](../lam_wave_ib/wave_ib.lay#L279-L299) / [`waveIbSolveFs1D`](../lam_wave_ib/wave_ib.lay#L301-L343) runs **all 9 `waveIbDoubleVec2D` dispatches** even when `nx = 8, 16, 64, or 128`! On a `128`-wide grid, levels `m7` (`stride=128`) and `m8` (`stride=256`) read all zeros (`Halo.Zero`) and copy `v7 -> v8 -> v9` for `0` mathematical effect — wasting `2` dispatches × `4` passes × `2` precond calls/BiCGSTAB iter = **`16` no-op dispatches per BiCGSTAB iteration**.
  2. **Over-materialized setup buffers in `waveIbAssembleCutSystem` (`22` dispatches + `18` intermediates)**:
     - `gx`, `gy`, `gz` are materialized to 3 separate `Complex[F64][N]` buffers, then `invDiag` is materialized, then `gxS`, `gyS`, `gzS` are materialized in 3 more dispatches, then `rbInt`, `cellRole`, `fsCol` are materialized in **3 separate dispatches** over `metrics` (`208 B/cell` read **8+ times**!).
     - `fsActive`, `fsGyS`, `fsGzReS`, `fsW1p`, `fsW23` are gathered in **5 separate dispatches** over `fsMap`.
     - Using `.unzipToBuf` can fuse `(gx, gy, gz)` (and `(gxS, gyS, gzS, rbInt, cellRole, fsCol)` and `(fsActive, fsGyS, fsGzReS, fsW1p, fsW23)`), eliminating **`10+` dispatches** and **`~6×` redundant reads of the `208 B/cell` `metrics` buffer** per assembly (critical inside `wave_ib_equilibrium_f64` where assembly runs on every outer iteration!).
  3. **Invariant setup recomputed inside `wave_ib_equilibrium_f64`**: `pts = metrics.map(_.pos)`, `rbInt`, `cellRole`, and `fsCol` depend only on static `metrics` — they never change across `Solver.converge` iterations, yet `waveIbAssembleCutSystem` recomputes and reallocates all 4 buffers every outer iteration.
  4. **Zero-copy `View` opportunities in `waveIbApplyOpScaled` & `waveIbSolveFs1D`**: `vFs = fsMap.map { idx => v(idx) }` and `vZmFs = fsMap.map { idx => v(idx - 1) }` materialize 2 separate `NF` buffers on every single operator apply and FS solve (could fuse `vZmFs` directly into `fsRow` / `v0` as `v(fsMap(k) - 1)` via `fsMap.view`, saving `1` dispatch per op apply and `3` per precond!).
  5. **Warm-starting BiCGSTAB in `wave_ib_equilibrium_f64`**: Currently initializes `x0 = 0.0` at every outer attitude step (`waveIbSolveCoreEq`), discarding the previous attitude's converged `phi` (which is already within `10^-2` of the new solution on later iterations).
* **Recommendations**:
  - Guard higher Kogge-Stone levels with `if (dims._1 > 64)`, `if (dims._1 > 128)`, `if (dims._1 > 256)` (host-dispatched `.lay` `if` costs 0 GPU time and cuts small/medium-grid dispatches by `22%–55%`).
  - Fuse `waveIbAssembleCutSystem` outputs with `.unzipToBuf`, and hoist static `(pts, rbInt, cellRole, fsCol)` outside `Solver.converge` in `wave_ib_equilibrium_f64`.
  - Eliminate `vZmFs` / `uZmFs` materialization by indexing `v(idx - 1)` directly inside the `fsRow` / `v0` pass.

---

#### 5. `lam_seakeeping/seakeeping.lay` (`sk_evolve_two_level_fsi_f64`): `76` Intermediate Buffers & `441` Dispatches/Call
* **Evidence from `lam stats`**:
  - `sk_evolve_two_level_fsi_f64`: **`max_dispatches = 71`**, **`441` dyn dispatches/call**, **`76` intermediate buffers**, `L_static = 1,461.4` (`597 KB` DRAM for a tiny 256-cell test).
  - Similarly, `vof3_evolve_two_level_f64` in [`lam_vof/vof3d.lay`](../lam_vof/vof3d.lay#L159-L262) has `15` dispatches and `10` intermediates.
* **Root Causes**:
  1. **Massive per-axis / per-component split dispatches**:
     - Before `Solver.evolve`: `fmXm..fmZp` (`6` `.toBuf` dispatches that just materialize shifted `fm`!), `apX/apY/apZ` (`3` dispatches), `apPX/apPY/apPZ` (`3` dispatches), `gzXm..gzZp` (`6` `.toBuf` dispatches!). `fmXm..fmZp` and `gzXm..gzZp` are trivial 1-op shifts/averages that could stay as zero-DRAM `View`s (or pack `gzX/Y/Z` as `3` `Complex` buffers via `unzipToBuf`), saving **`12` dispatches + `12` `f64[N]` allocations** immediately.
     - Inside every `Solver.evolve` step:
       - `uxBuf, uyBuf, uzBuf` (`3` dispatches) -> `fuxBuf, fuyBuf, fuzBuf` (`3` dispatches) -> `advUx, advUy, advUz` (`3` dispatches) -> `lapUx, lapUy, lapUz` (`3` dispatches) -> `velStar` (`1` dispatch): **`13` separate dispatches + `13` full-grid DRAM round-trips** just for momentum prediction!
       - `advA` + `lapA` + `alphaNext`: **`3` dispatches** instead of **1 fused 7-point stencil dispatch** (both read the exact same 6 neighbors of `a`!).
       - `advUx..advUz` + `lapUx..lapUz` + `velStar`: all 6 read the exact same 6 neighbors of `vel` — fusing `(adv, lap)` for `Vec3` velocity into **1 dispatch** (reading `vel` + `fux/y/z` + `apX/Y/Z`) collapses **`10` dispatches into `1–2`**, cutting per-step DRAM traffic by **~3×**!
       - `betaX, betaY, betaZ` (`3` dispatches), `buoyX, buoyY, buoyZ` (`3` dispatches), `usX, usY, usZ` (`3` dispatches — `velStar` is already a `Buf[Vec3[F64], N]`, so `velStar.view.shift3d` avoids splitting into `usX/Y/Z`!).
  2. **Inside `Solver.pcg` (`skCutPoissonApply`)**: [`skCutPoissonApply`](../lam_seakeeping/seakeeping.lay#L261-L289) executes **`2` dispatches per PCG iteration** because it materializes `vm = v * pFree` to a `Buf[F64, N]` before shifting `vm`. Because `betaX/Y/Z` are zero on solid/wall faces and `pFree` is already available, masking `v` inside the stencil (`shift3d` on `v` and `pFree`, or zeroing `beta` across `pFree=0` boundaries once during `betaX/Y/Z` setup!) eliminates the extra `vm` dispatch and halves DRAM traffic per PCG iteration (**~40–50% faster PCG**!).
* **Recommendations**:
  - Fuse `advA + lapA + alphaNext` into 1 dispatch, fuse `advU + lapU + velStar` directly over `vel.view.shift3d` into 1–2 dispatches (using `unzipToBuf` for `(fux, fuy, fuz)` or computing face velocities inline), and drop the `usX/usY/usZ`, `fmXm..fmZp`, and `gzXm..gzZp` intermediate `.toBuf`s.
  - Eliminate `vm.toBuf` inside `skCutPoissonApply` by absorbing `pFree` neighbor masking into `betaX/Y/Z` (or shifting `v` + `pFree` as views), cutting PCG dispatches in half.

---

### Tier 2 — Significant Hot-Path Compute & Bandwidth Wins (`1.3×–3×` Speedup Potential)

#### 6. `lam_froude/froude.lay` & `stdlib/panels.lam`: `14,676`-Line Synthesized AD Tape for `quad1Img` (`W_dyn = 36,826` / `10,705`)
* **Evidence from `lam stats` & `lam grad`**:
  - `f5_katz_plotkin_4img_jac`: `W_dyn = 36,826.5`; `bodyDual3`: `W_dyn = 10,705.0`; `f8_quad_1img_jac`: `W_dyn = 10,233.0`.
  - `lam grad -word quad1Img lam_froude/froude.lay` synthesizes **`14,676` lines** of AD code!
  - In `lam_froude`, `atan2Of` (`cost = 110.60`, 3 half-angle `sqrt`s + 8-term Horner) and `Float.lnPos` (`cost = 16.55 + 27.30 + 47.45 = 91.30`, 5 chained `sqrt`s + 7-term Horner + `exp`) are differentiated *through their polynomial/sqrt approximations* on every edge (`6` `lnPos` + `2` `atan2Of` per quad)!
* **Root Causes**:
  1. **Missing analytical `grad fastLn` / `grad fastAtan2` overrides in `stdlib/core` or `lam_froude`**: `lam_rankine/rankine.lay` already defines compact analytical `grad fastLn` and `grad fastAtan2` (2-line backward rules `dOut / x` and `(x, -y) * dOut / r^2`), but `lam_froude` and `stdlib/panels.lam` do not use them! Every `quad1Img.fwd/bwd` call tapes and backpropagates through `30` `sqrt`s, `6` `exp`s, and `58` Horner terms.
  2. **Eager near-field evaluation in `stdlib/panels.lam:quadSd`**: [`quadSd`](../stdlib/panels.lam#L207-L228) evaluates both `triSd` triangles even when `rho >= 6.5` (`wFar == 1.0`), and [`body4ImgEval`](../lam_froude/froude.lam#L82-L90) / [`symQuadSum`](../lam_froude/froude.lam#L76-L80) use eager `select(ySym, ...)` / `select(hasZ, ...)` instead of lazy `if` (evaluating all 4 images even when `ySym=false` or `hasZ=false`).
  3. **In `lam_froude/froude_stage1.lam`**: `wake1ImgEval` and `wake1ImgDual2` always compute both `cExact` (2 `triC` solid angles = 2 `atan2Of`s) AND `cReg` (`atan2Of`) even when far downstream (`wDn == 1.0`) or upstream (`wDn == 0.0`). Guarding with `if (wDn <= 0.0)` / `if (wDn >= 1.0)` avoids `2` `atan2` calls per far-wake entry (cutting `wakePrimal4Img` / `wakeDual3_4Img` `W_dyn` by `~50%–65%`).
* **Recommendations**:
  - Move `fastLn` and `fastAtan2` analytical `@grad` overrides into `stdlib` (or `froude.lay`) so `quad1Img.fwd/bwd`, `wake1Img.fwd/bwd`, `bodyDual3`, and `wakeDual3` skip differentiating the 5-`sqrt` `lnPos` and 3-`sqrt` `atan2Of` bodies (**massive AD shader shrinkage + `~3×–5×` lower `W_dyn` on `f5`/`f6`/`f8`/`f9`/`bodyDual3`/`wakeDual3`**).
  - Switch `symQuadSum`, `body4ImgEval`, `symWakeSum`, `wake4ImgEval` from `select` to `if`, and add `if (rho >= 6.5)` early-out in `quadSd` and `wDn` early-out in `wake1ImgEval` / `wake1ImgDual2`.

---

#### 7. `lam_interfoam/interfoam.lay`, `lam_seakeeping/seakeeping.lay`, & `lam_vof/vof3d.lay`: VOF Multi-Dispatch Overhead & Redundant Recomputation
* **Evidence from `lam stats`**:
  - `if1a_cicsam_limiters` & `if1b_cicsam_advance`: **`5` dispatches/call, `4` intermediates** (`14.6 KB` / `13.4 KB` DRAM vs `3.8 KB` for `if2`..`if5`). Same in `sk1a_cicsam_limiters` & `sk1b_cicsam_advance` (`45.1 KB` / `42.2 KB` DRAM vs `12.5 KB` for `sk2`..`sk5` — **3.6× the DRAM traffic of a full momentum or Poisson step!**).
  - `vof1_mules_limiters` (`W_dyn = 844.7`) & `vof2_mules_advance` (`W_dyn = 838.8`): **`2` dispatches/call**, only `1` intermediate (`gsqBuf`), but **~1.8× higher `W_dyn`** than `if1a/if1b` (`469.6` / `452.6`).
* **Root Causes**:
  1. **`if1a/if1b` and `sk1a/sk1b` run 3 separate dispatches for `ex`, `ey`, `ez` (`fxTot`, `fyTot`, `fzTot`)**: Each of the 3 axes reads the entire `40 B` (`interfoam`) or `52 B` (`seakeeping`) `grid` buffer (`4` shifted stencil taps!) plus `gsqBuf` in a **separate GPU dispatch**! Combining `(ex, ey, ez)` into a single `.unzipToBuf` pass (or packing `Vec3`/`Arr` of 3 east fluxes) reads `grid` and `gsqBuf` **once** instead of **3 times** — cutting `if1a/if1b` and `sk1a/sk1b` from **`5` dispatches to `3` dispatches** and cutting DRAM reads by **`~45%–55%`**!
  2. **`sk1a` + `sk1b` (and `if1a` + `if1b`) recompute `gsqBuf` and all 3 `EastFlux`es twice** because the two stages are split into separate kernels (required only if the host invokes them separately; if fused into a single `sk1_vof_mules_step` / `if1_vof_mules_step` kernel, `gsqBuf` and `(ex, ey, ez)` are computed **once** and reused for both Zalesak Pass 1 and Pass 2 — cutting VOF compute & dispatches nearly in **half**, from `10` dispatches down to `4`!).
  3. **`vof1` / `vof2` (`lam_vof/vof3d.lam`) still use the old unoptimized CICSAM + `sqrt` + double-evaluated West faces**: Unlike `stdlib/vof.lam:cicsamFaceFlux` (division-free, `sqrt`-free) and `interfoam`'s `shift3d` West pull, `vof3d.lay` evaluates both `computeAxisEastFlux` and `computeAxisWestFlux` (6 flux evaluations per cell instead of 3!) and [`vofEastFluxes`](../lam_vof/vof3d.lam#L9-L51) still contains a `sqrt` and `td / cfl` division + `cL._1.im.cos` per face (`6` `cos` calls per cell!).
  4. **In `lam_seakeeping/seakeeping.lam` (`sk2`, `sk3`, `sk4`, `sk5`)**:
     - Notice in `lam stats`: `sk4_prgh_poisson` (`18` dispatches/step — the single hottest kernel in the entire 26-dispatch seakeeping pipeline!) has **`W_dyn = 420.08`** vs `if4_prgh_poisson`'s **`141.19`** (**`3.0×` higher `W_dyn`**!). Why? Because `sk4PrghPoissonCell` calls `stokesWavePrgh(pos, cfg, sea, spInOf(bc))` **unconditionally on every cell** (computing `wK = (wKx^2 + wKy^2).sqrt`, `cos(psi)`, `sin(psi)`, **3 `exp` calls** in `waveVertProfile`, even when `spInOf(bc) == 0.0`, which is true for `> 80%` of the tank!). Similarly `sk1bUpdateCell`, `applyVelBc` (`sk2` and `sk5`), and `sk3PrghRhsCell` all compute the full primary Stokes wave (`sqrt`, `cos`, `sin`, `3× exp`) on **every interior fluid cell** where `spIn == 0.0`!
     - Wrapping primary Stokes evaluation in `if (spIn > 0.0) ... else 0.0` (just like `useSea` already does!) eliminates `sqrt`, `cos`, `sin`, and `3× exp` across `~85%` of the grid on **`23` of the `26` dispatches per step** (`sk1b`, `sk2`, `sk3`, `18 × sk4`, `sk5`) — cutting `sk4` `W_dyn` from `~420` down toward `~160` (**`~2.5×` lower ALU on 18 dispatches/step**)!
     - Also in `sk0_sdf_hull`: [`hullSdfChi`](../lam_seakeeping/seakeeping.lam#L55-L96) computes `quatRotTranspose` (`18` muls + `15` adds) **inside `grid.map` per cell** instead of hoisting `rotT` outside `grid.map` (even though `RESULTS.md` notes it was hoisted in v1, the v2 `.lam`/`.lay` rewrite moved `quatRotTranspose` back inside `hullSdfChi`!).
* **Recommendations**:
  - **Highest-leverage seakeeping win**: Guard primary `stokesWaveAlpha` / `stokesWaveVel` / `stokesWavePrgh` with `if (spIn > 0.0)` in `seakeeping.lam`, and hoist `rotT` outside `grid.map` in `sk0_sdf_hull`.
  - Fuse `(ex, ey, ez)` in `if1a`/`sk1a` and `(fxTot, fyTot, fzTot)` in `if1b`/`sk1b` using `.unzipToBuf` (`5 -> 3` dispatches, `-45%` DRAM), and consider a fused `if1_cicsam_step` / `sk1_cicsam_step` kernel (`10 -> 4` dispatches).
  - In `lam_vof/vof3d.lay`, hoist `cos(theta)` once per cell and switch to `stdlib.vof.cicsamFaceFlux` (or East-only `shift3d` pull) to cut `vof1`/`vof2` `W_dyn` by `~2×`.

---

#### 8. `lam_urans/urans.lay` & `lam_les/les.lay`: Duplicate `d3q19Moments` & Always-On Dual SGS Closure
* **Evidence from `lam stats`**:
  - `u4_d3q19_sa_urans_step`: `W_dyn = 519.47` (`1` dispatch, `0` intermediates).
  - `les4_d3q19_les_step`: `W_dyn = 668.47` (`1` dispatch, `0` intermediates).
* **Root Causes**:
  1. **Duplicate `d3q19Moments(fStr)` in BOTH `u4` and `les4`**:
     - [`u4_d3q19_sa_urans_step`](../lam_urans/urans.lay#L57-L58) calls `d3q19Moments(fStr)` to get `uLoc`, then immediately calls `rlbmCollide(fStr, nuOld, nu0)`, whose very first line calls `d3q19Moments(fStr)` a **second time**!
     - [`les4_d3q19_les_step`](../lam_les/les.lay#L50-L51) does the exact same thing (`d3q19Moments(fStr)` followed immediately by `hrrCollide` calling `d3q19Moments(fStr)` again!).
     - `d3q19Moments` costs **`~60` `W_dyn`** (including a division `1.0 / rho`) — eliminating the duplicate call saves `~10%–12%` of total per-cell ALU in both `u4` and `les4` for free.
  2. **Always evaluating BOTH Vreman AND WALE in `vremanWaleSgs`**:
     - [`vremanWaleSgs`](../stdlib/turbulence.lam#L42-L63) (`W_dyn = 251.0` — **`38%` of the entire `les4` kernel!**) always computes both Vreman (`nuVremanUnit`) and WALE (`g2 = h * h` full `3×3` matrix multiply + 3 `sqrt`s + division), even though every production LES run sets either `cWale == 0.0` (pure Vreman) or `cVreman == 0.0` (pure WALE)! Guarding with `if (cWale > 0.0)` / `if (cVreman > 0.0)` (uniform branch across all GPU threads -> zero warp divergence!) cuts `les4` `W_dyn` by **`~150–170` ops/cell (`-25%`)** in pure Vreman mode!
  3. **Eager `bounceBack` and `lerpC19` on every fluid cell**: Both `u4` and `les4` compute `bounceBack(fStr)` and `lerpC19(fCol, eqInf, spongeRate)` via `select(bc == 1, ...)`, even though `> 90%` of cells are interior fluid (`bc == 0`). For `bc == 1` (solid), computing `rlbmCollide`/`hrrCollide` (`~287`/`~529` ops) is wasted.
* **Recommendations**:
  - Return `uLoc` from `rlbmCollide` / `hrrCollide` (or pass `(rho, u)` in) to eliminate duplicate `d3q19Moments` in `u4` and `les4`.
  - Guard Vreman and WALE branches in `vremanWaleSgs` with uniform `if (cVreman > 0.0)` / `if (cWale > 0.0)` (preserving `@grad` if ever needed; neither `urans` nor `les` is `@grad`).

---

#### 9. `lam_kochin/kochin_core.{lam,lay}` & `lam_ad/kochin_ad.lay`: Redundant Trig, `exp` Branching, and Repeated Panel Prep
* **Evidence from `lam stats`**:
  - `k3_kochin_spectrum`: `W_dyn = 20,062`, `6` dispatches, `3` intermediates (`modeCtxs`, `bodyAmps`, `wakeAmps`).
  - `k4_wave_resistance`: `W_dyn = 20,225`, `9` dispatches, `5` intermediates (`sigmas` materialized!).
  - `ad2_mesh_vertex_grad`: `W_dyn = 73,194`, `4` dispatches, `2` `KochinBodyPanel[P]` (`328*P B`) intermediates.
* **Root Causes**:
  1. **2× trig calls per Gauss node & per Kelvin wake point**:
     - [`panelModeEval`](../lam_kochin/kochin_core.lam#L31-L34) computes `(-px - py).cis` AND `(-px + py).cis` — **`4` F64 trig calls (`2` `cos`, `2` `sin`, `112` `W_dyn`!) per Gauss node × 9 nodes = `1,008` `W_dyn` per panel-mode pair**! When `ySym == true` in [`kelvinPointModeContrib`](../lam_kochin/kochin_core.lam#L75-L79), `amp.p == amp.m` allows factoring out `cos(py)` (`tp + tm = -2 * (amp.re * sin(px) + amp.im * cos(px)) * cos(py)` — `3` trig calls instead of `4`). Even more significantly (with or without `ySym`), `cexp` in [`segPhaseSign`](../stdlib/waves.lam#L38-L54) evaluates **`3` full `Complex.cexp` (`3 exp + 3 cos + 3 sin` = `252` `W_dyn` in F64!)** eagerly (`zMid`, `zA`, `zB`) for BOTH `+sign` and `-sign` (`6` `cexp`s = `504` `W_dyn` per wake segment!), even though `zMid` is only needed when `small == true` (`mag2 < 1e-4`), and `reA, reB` (the two `exp` calls!) are **identical** for `sign = +1` and `sign = -1`!
     - Sharing `ea = (pa.z * kappa).exp`, `eb = (pb.z * kappa).exp`, `cxa = (-pa.x * kx).cis`, `cya = (-pa.y * ky).cis`, `cxb`, `cyb` across `+1` and `-1` in `segPhasePair` and guarding `zMid` with `if (small)` cuts `segPhasePair` `exp` calls from **`6` down to `2`** (`-67%` `exp`!) and `sin`/`cos` calls from **`12` down to `8`** (`-33%`!).
  2. **Eager `exp` + `cis` on inactive/deeply submerged panels**: In [`panelModeEval`](../lam_kochin/kochin_core.lam#L27-L36), `select(active, q.w * select(active, argZ, 0.0).exp, 0.0)` still evaluates `exp(0.0)` AND both `.cis` calls (`140` `W_dyn` in F64!) even when `argZ <= -45.0` (very common at high `kappa` for submerged foils/keels!). Replacing with `if (active) { ... } else { acc }` skips all 5 SFU calls on attenuated quadrature points!
  3. **Unnecessary `sigmas` buffer dispatch in `computeWaveResistance` & `ad1_mode_adjoints`**: `val sigmas = sigmaWeights.map { sw => sw.re }` materializes a `Buf[F64, M]` just to pass to `computeSpectrum`. Passing `sigmaWeights` directly (or accepting a `View[F64, M]`) removes `1` dispatch + `1` intermediate buffer in `k4`, `ad1`, `kochinMeshRw`, `kochinCoeffsRw`, and `kochinCoeffsRwF32`.
  4. **Duplicate `modePhaseCtx` & `waveDisp` calls**:
     - `ad1_mode_adjoints` computes `modePhaseCtx` once inside `computeSpectrum` and **again** in the final `sigmaWeights.zip(spec).map` pass.
     - `wakeModeEval` recomputes `waveDisp(sig, nu)` (including `2` F64 `sqrt`s = `56` `W_dyn`) inside the inner `M × W` `reduce2d` loop instead of taking precomputed `modeCtxs`!
  5. **`ad2_mesh_vertex_grad` recomputes `panelPrep` twice**: Once into `prepped = quadsWithMeta.map { panelPrep(...) }` (allocating `328*P` B), and then again inside `panelPrep.vjp(qm.quad, qm.meta, glCtx)(dBp)` at the end.
* **Recommendations**:
  - Guard `if (active)` inside `panelModeEval`'s 9-point fold and `wakeModeEval` (`maxZ * kappa > -45.0`).
  - Refactor `segPhasePair` to share `exp(pa.z * kappa)` / `exp(pb.z * kappa)` across `+1`/`-1` and guard `zMid` with `if (small)`.
  - Pass precomputed `modeCtxs` into `wakeModeEval` (eliminating `M × W` `waveDisp` `sqrt` calls) and return/reuse `modeCtxs` in `ad1_mode_adjoints`.

---

#### 10. `stdlib/sdf_brick.{lam,lay}` & `lam_sdf_brick/sdf_raymarch.lay`: Redundant Fine-Prep Work, O(B·N) Single-Brick AD, & Raymarcher Intermediate Buffers
* **Evidence from `lam stats`**:
  - `brick_sample_f64`: `W_dyn = 3,605`; `two_level_sample_f64`: `W_dyn = 4,048`; `craft_csg_phi_f64`: `W_dyn = 9,966`.
  - `two_level_chi_f32`: `W_dyn = 1,442.6` (almost identical to `brick_chi_f32` `1,378.3`, and `sk0_sdf_two_level_hull` = `1,319.9` vs analytic `sk0_sdf_hull` = `177.0` — **`7.5×` more ops**!).
  - `sdf_raymarch.lay`: **`L_static = 8,417.2`** (highest in the entire repo!), `render_two_level_sdf` `L_static = 2,683.9`, `render_sdf_craft` `L_static = 1,771.1`, **`8` full-frame intermediate buffers (`144*N` bytes = `~298 MB` at `1920×1080`!)**.
* **Root Causes**:
  1. **`sampleTwoLevelPoints` always runs `quadBasis1D` (3 × `floorNonNeg16` + derivatives!) BEFORE checking `inFineBox`!** Look at [`sdfTwoLevelFinePrep`](../stdlib/sdf_brick.lam#L198-L214): it computes `inFineBox`, then **unconditionally calls `sdfBrickPrepFolded`** (running `3 × 16 = 48` floor steps + all basis weights and derivative weights!) even for points outside the fine box (`~80%–95%` of a CFD domain!) that immediately fall through to the coarse branch! (Notice `sdf_raymarch.lay` already has `sdfInFineBox` specifically to avoid this, but `stdlib/sdf_brick.lay` doesn't use it!)
  2. **`sampleChiView`, `sampleTwoLevelChiView`, `sampleTwoLevelBrickPhi`, and `sk0_sdf_brick_hull` compute full 3D analytical gradients (`dPhi`, `dbx/dby/dbz`, `sdfEvalFromArr27`) and throw `dPhi` away!**
     - `sdf_brick.lam` already has value-only `quadBasis1DPhi` and `sdfEvalPhiFromArr27` (skipping all derivative weights, `9` z-line derivative dots, `3` y-slice derivative dots, `3` x-derivative dots, and `rotT.transpose.mulVec`), yet `sampleChiView`, `sampleTwoLevelChiView`, `sampleTwoLevelBrickPhi`, `sampleCraftChi4`, and `sk0_sdf_brick_hull` all call full `sdfBrickPrep` + `sdfEvalFromArr27` and discard `._2`!
     - Using value-only `quadBasis1DPhi` + `sdfEvalPhiFromArr27` + deferred `sdfInFineBox` will cut `two_level_chi_f32`, `brick_chi_f32`, `sk0_sdf_brick_hull`, and `sk0_sdf_two_level_hull` `W_dyn` by **`~40%–55%`**!
  3. **`floorNonNeg16` runs 16 iterations even for small bricks**: Most coarse bricks are `<= 64` or `<= 256` nodes/axis (`6`–`8` bits), and fine bricks are `<= 2048` (`11` bits). Adding a branchless or host-checked `floorNonNeg8` / `floorNonNeg11` / `floorNonNeg16` dispatch (as `sdf_raymarch.lay` already does with `coarseSmall` / `fineSmall`!) cuts floor ALU by **`31%–50%`** on every single brick query.
  4. **`sampleTwoLevelBrickPhi.bwd` repeats `sdfFoldBodyPointFull` + `sdfTwoLevelFinePrep` + `slots(slotIdx)` `3` separate times per point** (`perPt`, `fineRecs`, and `coarseRecs` are 3 separate lazy views over `pts`, and `scatterTwoLevelStencil27` runs `3` passes over `fineRecs` and `3` passes over `coarseRecs` = **`7` redundant evaluations of `sdfTwoLevelFinePrep` per point** in `bwd`!). Materializing `fineRecs` / `coarseRecs` once (or checking if `scatterAdd` fuses them) avoids re-running `7 × 48` floor steps per point in AD backward passes.
  5. **Single-brick `sampleBrickPhi.bwd` & `sampleAtlasBrickPhi.bwd` are still `O(B * N)` `reduce2d`** instead of `O(27 * N)` `scatterAdd` (already noted in code comments; worth porting `scatterTwoLevelStencil27` to single/atlas bricks too).
  6. **`sdf_raymarch.lay` memory footprint & code duplication**:
     - Allocates `8` full-resolution intermediate buffers (`RayHit[N]`, `SdfHitSample[N]`, 3× `Vec3[N]`, 3× `VoxOut[N]` = `144 B/pixel`), even in `mode = 0` where slice/voxel stages are passthrough copies (`colSlice`, `voxStage` still copy `Vec3[N]` / `VoxOut[N]` across full-frame DRAM!).
     - Inlines identical two-level lookup + 27-point gather boilerplate **4+ times** inside `render_two_level_sdf` (`L_static = 2,683.9`, driving massive Metal shader size and compile time). Factoring a helper for the two-level phi lookup reduces shader bloat and improves instruction cache locality.

---

### Tier 3 — Smaller Cleanups & `stdlib` Micro-Optimizations

1. **`stdlib/core.lam:atan2Of` & `Float.lnPos` precision-adaptive F32 paths**:
   - Currently `atan2Of` (`cost = 110.60`, 3 half-angle `sqrt`s + 8-term Horner) and `Float.lnPos` (`cost = 91.30`, 5 `sqrt`s + 7-term Horner + `exp`) run the full `F64` (`< 5e-13`) polynomial depth even in `F32` kernels (`lam_froude`, `froude_stage1`, `sdf_raymarch`)! In `F32`, 2 half-angle reductions + 4-term Taylor for `atan2` and 3 `sqrt`s + 4-term `atanhHorner` for `lnPos` already achieve `< 1 ULP` (`~1e-7`) at **`~40%–50%` lower `W_dyn`**.
2. **`stdlib/vec.lam:Vec3./`**:
   - [`Vec3./`](../stdlib/vec.lam#L42) computes `Vec3(x / s, y / s, z / s)` (**`3` scalar divisions** instead of `val inv = 1.0 / s; Vec3(x * inv, y * inv, z * inv)` — **`1` division + `3` muls**). `lam stats` shows `Vec3./` is called **`312` times in `sdf_raymarch`**, **`73` times in `rankine`**, **`38` times in `vof3d`**, **`32` times in `interfoam`**, and **`21` times in `urans`**. Same for `Complex./` (`2` divisions -> `1` inv + `2` muls).
3. **`lam_seakeeping/seakeeping.lam:sk6ForceCell` & `sk3AxisDiv`**:
   - `sk3AxisDiv` calls `hullBodyVel(cp._2._1, cfg)` and `hullBodyVel(cm._2._1, cfg)` (each doing a 3D cross product) **6 times per cell** even when `hapP == 0 && hapM == 0` (every cell outside the hull band, `> 95%` of the grid!).
   - `sk6ForceCell` computes `dsMag = ds.normSq.sqrt`, `muWet`, and `hullBodyVel` on every cell even when `ds == 0` (outside the thin hull surface band). Guarding with `if (ds.normSq > 0.0)` skips `sqrt` + cross product on `> 95%` of cells.

---

## 3. Summary Priority Matrix

| Priority | Issue | Target Files | Primary Bottleneck (`lam stats`) | Optimization | Expected Impact |
|---|---|---|---|---|---|
| **P0** | [#24](https://github.com/electricshipwrights/laminate-physics/issues/24) | [`lam_seakeeping/seakeeping.lam`](../lam_seakeeping/seakeeping.lam) | `sk4` `W_dyn=420` (`3×` `if4`) on `18` disp/step | Guard primary Stokes waves with `if (spIn > 0.0)`; hoist `rotT` in `sk0` | **~2×–2.5× lower ALU on 23/26 dispatches/step** |
| **P0** | [#25](https://github.com/electricshipwrights/laminate-physics/issues/25) | [`stdlib/sdf_brick.lam`](../stdlib/sdf_brick.lam), [`.lay`](../stdlib/sdf_brick.lay) | `two_level_chi_f32` `W_dyn=1443`; `sk0_sdf_two_level` `1320` | Defer `quadBasis1D` behind `sdfInFineBox`; use value-only `Phi` path for `chi`/`phi`; `floorNonNeg11` | **~45%–55% `W_dyn` cut** across `sdf_brick`, `seakeeping`, `vof3d`, `wave_ib` |
| **P0** | [#26](https://github.com/electricshipwrights/laminate-physics/issues/26) | [`lam_rankine/rankine.lay`](../lam_rankine/rankine.lay) | `r5` `W_dyn=3.91M`, `600` disp; `r3/r4` `195k–267k` | `if (rho >= 6.5)` far-field fast-path; hoist `phiX` out of `r5`; skip `muRL` in `r3`/`r5`; `if` vs `select` in `aCoupled` | **5×–10× faster** Rankine assembly & `r5` equilibrium |
| **P0** | [#27](https://github.com/electricshipwrights/laminate-physics/issues/27) | [`lam_hydro/hydrostatics.lam`](../lam_hydro/hydrostatics.lam), [`.lay`](../lam_hydro/hydrostatics.lay) | `g5/g6` `W_dyn=3.4M`; `m2` `191` disp/call | Pre-rotate hull by `phi` once; volume-only inner `solveZwl`; exact `(A_wp, I_L)` Newton step in `m2` | **2×–3× faster `g3/g5/g6`**, **6×–8× fewer dispatches in `m2`** |
| **P1** | [#28](https://github.com/electricshipwrights/laminate-physics/issues/28) | [`stdlib/sdf_foil.lam`](../stdlib/sdf_foil.lam), [`.lay`](../stdlib/sdf_foil.lay) | `h105_sdf2_f64` `W_dyn=350k` / `58.7k` F32 | Value-only `h105PointVal` for seeds/comparisons; return `(u, d2)` from `h105Foot`; lazy `if` in camber/thickness | **~2×–3× lower `W_dyn`** per foil query |
| **P1** | [#29](https://github.com/electricshipwrights/laminate-physics/issues/29) | [`lam_wave_ib/wave_ib.lay`](../lam_wave_ib/wave_ib.lay) | `wave_ib_equilibrium_f64` `18,560` disp, `37.9 MB` DRAM | Dynamic Kogge-Stone depth (`if (nx > 64/128/256)`); `unzipToBuf` assembly fusion; hoist static buffers; warm-start `phi` | **30%–55% fewer dispatches** & **~2× faster equilibrium** |
| **P1** | [#30](https://github.com/electricshipwrights/laminate-physics/issues/30) | [`lam_seakeeping/seakeeping.lay`](../lam_seakeeping/seakeeping.lay) | `sk_evolve_two_level_fsi_f64` `76` intermed., `441` disp | Fuse `adv+lap` into 1–2 passes; drop `fmXm/gzXm/usX` `.toBuf`s; absorb `pFree` to cut `skCutPoissonApply` from 2->1 disp | **~2× fewer dispatches & ~2×–3× less DRAM traffic** |
| **P1** | [#31](https://github.com/electricshipwrights/laminate-physics/issues/31) | [`lam_froude/froude.lay`](../lam_froude/froude.lay), [`stdlib/panels.lam`](../stdlib/panels.lam) | `f5` `W_dyn=36.8k`; `quad1Img` AD = `14,676` lines | Add analytical `grad fastLn`/`fastAtan2`; `if` for `ySym`/`hasZ`/`rho >= 6.5` & wake `wDn` | **3×–5× smaller/faster AD**, **~2× faster wakes** |
| **P1** | [#32](https://github.com/electricshipwrights/laminate-physics/issues/32) | [`lam_interfoam/interfoam.lay`](../lam_interfoam/interfoam.lay), [`lam_seakeeping/seakeeping.lay`](../lam_seakeeping/seakeeping.lay) | `if1a/1b` & `sk1a/1b` `5` disp, `3.6×` DRAM of `sk2..5` | Fuse `(ex, ey, ez)` with `.unzipToBuf` (`5 -> 3` disp); optional fused `1a+1b` (`10 -> 4` disp) | **40%–55% lower VOF DRAM & dispatches** |
| **P2** | [#33](https://github.com/electricshipwrights/laminate-physics/issues/33) | [`lam_urans/urans.lay`](../lam_urans/urans.lay), [`lam_les/les.lay`](../lam_les/les.lay), [`stdlib/turbulence.lam`](../stdlib/turbulence.lam) | `les4` `W_dyn=668`, `u4` `W_dyn=519` | Remove duplicate `d3q19Moments`; uniform `if` guard on Vreman vs WALE | **-10% ALU in `u4`**, **-35% ALU in `les4`** |
| **P2** | [#34](https://github.com/electricshipwrights/laminate-physics/issues/34) | [`lam_kochin/kochin_core.lam`](../lam_kochin/kochin_core.lam), [`stdlib/waves.lam`](../stdlib/waves.lam) | `k3`/`k4` `W_dyn=20k`; `ad2` `73k` | `if (active)` in `panelModeEval`; share `exp` in `segPhasePair`; pass `modeCtxs` to `wakeModeEval` | **20%–40% faster Kochin spectrum & wake** |
| **P2** | [#35](https://github.com/electricshipwrights/laminate-physics/issues/35) | [`stdlib/vec.lam`](../stdlib/vec.lam), [`lam_vof/vof3d.lay`](../lam_vof/vof3d.lay) | `Vec3./` 3 divs; `vof1/2` `W_dyn=845` | Reciprocal mul in `Vec3./` & `Complex./`; reuse `stdlib.vof.cicsamFaceFlux` + East-only shift in `vof3d` | **~2× lower `vof1/2` `W_dyn`**, repo-wide div reduction |
