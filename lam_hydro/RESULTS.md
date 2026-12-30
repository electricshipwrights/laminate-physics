# Laminate Hydrostatics & Roll-Damping Co-Design (`lam_hydro/`)

> **Provenance & freshness note:** Reflects current **`origin/main`** (PR #256 `MeshTri[F64] + SE(3)` hydrostatics migration and PR #194 `@grad` variational B-spline roll-damping co-design). Legacy station-polygon kernels (`g1`–`g6`, `m1_hull_hydro_bml`, `m2_hull_equilibrium`) were removed in PR #256 in favor of exact watertight triangle-mesh integration (`stdlib/mesh.lay` + `hydrostatics.{lam,lay}`).

## 1. Current Laminate v2 Source & Verification Ledger

| Module | Total Lines | SLOC (non-blank/non-comment) | Entrypoints | Fixture Cases | Purpose |
|---|---:|---:|---:|---:|---|
| [`lam_hydro/hydrostatics.lam`](hydrostatics.lam) | `223` | `138` | — | — | Exact 3D Divergence Theorem & 2D Green's Theorem closed-mesh hydrostatics algebra |
| [`lam_hydro/hydrostatics.lay`](hydrostatics.lay) | `348` | `289` | `6` | `14` (`problems.json`) | `MeshTri[F64]` + `SE(3)` hydrostatics, 1-DOF/2-DOF equilibrium (`Solver.converge` + IFT `@grad`), free-trim `GZ` curves & IMO stability summaries |
| [`lam_hydro/hull_roll_opt.lay`](hull_roll_opt.lay) | `293` | `231` | `1` (`@grad`) | `2` (`problems_hull_roll_opt.json`) | End-to-end `@grad` variational bicubic B-spline hull CAD + Kato/Ikeda/bilge-keel viscous roll-damping co-design (`stdlib/roll_damping.lam`) |
| **Package Total** | **`864`** | **`658`** | **`7`** | **`16`** | **100% pass VM, C99 (`-O3`), `c-emu`, Metal (`df64`), `@grad` FD, Swift 6** |

### Language & Compiler Model (Laminate v2)
**[Laminate v2 (`electricshipwrights/laminate`)](https://github.com/electricshipwrights/laminate)** separates per-thread algebra (`.lam`) from multi-dispatch buffer/view stages (`.lay`):
1. **Unboxed Register Value Types**: `MeshTri[F64]`, `RigidPose[F64]` (unit quaternion `SE(3)`), `MeshHydroResult`, and `Vec3[F64]` lower to flat SSA registers with zero runtime heap allocation.
2. **Dense Buffers, Parallel Combinators & Implicit Differentiation**: `Buf` / `View` (`map`, `reduce2d`, `sum`, `shift3d`), `Solver.luSolve`, and `Solver.converge` with Implicit Function Theorem (`@grad`) reverse-mode differentiation compile directly to IEEE C99 (`-O3`), Apple Metal (`df64`), Swift 6 bindings, and `.lamp` studio bundles.

---

## 2. Watertight `MeshTri[F64] + SE(3)` Hydrostatics (`hydrostatics.{lam,lay}`, PR #256)

Replaces fixed-station 2D polygon slicing with exact 3D Divergence Theorem submerged-volume/moment integration and 2D Green's Theorem waterplane cut-edge integration over any closed, outward-oriented triangle mesh (`Buf[MeshTri[F64], NT]`, sharing `stdlib/mesh.lay`). Arbitrary hull topologies — monohulls, catamarans, trimarans, SWATHs, bulbous bows, stepped hulls, and moonpools — are handled identically with zero station-polygon truncation error.

- **Active Kernels (`6` entrypoints, `14` test cases in `lam_hydro/problems.json`)**:
  1. `hydro_mesh_widen_f32`: GPU adapter widening `MeshTri[F32]` (from `lam_cad/cad_import.lamp` or `hull_cad`) to `MeshTri[F64]`.
  2. `@grad hydro_mesh_eval`: Fixed-pose `MeshHydroResult` (`vol`, `cb`, `swet`, `awp`, `cf`, `bmT`, `bmL`, `volTotal`); exact `@grad` wrt triangle vertices and `RigidPose[F64]` (`-d(vol)/d(cg.z) == awp`).
  3. `@grad hydro_mesh_eq_1dof`: 1-DOF vertical heave equilibrium (`vol == targetVol`) via `Solver.converge` + IFT `@grad`.
  4. `@grad hydro_mesh_eq_2dof`: Coupled 2-DOF heave + trim equilibrium (`vol == targetVol`, `vol*(cb.x - cg.x) == mYExtVol`) returning `MeshEqResult` (`pose`, `gz`, `swet`, `bmT`, `bmL`).
  5. `hydro_mesh_gz_curve`: Parallel free-trim 2-DOF equilibrium sweep across arbitrary `H` heel angles (`Buf[MeshGzPoint, H]`).
  6. `hydro_mesh_stability`: Parallel free-trim `GZ(phi)` sweep reduced to `MeshStabilitySummary` (`trim0`, `maxGz`, `phiMaxGz`, `avs`, `dynArea`, `gmT0`).
- **Enclosed-Volume Safety**: Every equilibrium and stability kernel verifies `volTotal > 0` and `0 < targetVol < volTotal`, flagging out-of-range targets or inverted/open meshes via non-zero `faultBits`.

### Verified Accuracy (M1 Analytic, Literature Hull Tables & Cross-Code Benchmarks)

Run via `python3 scripts/run_validation.py`, `python3 scripts/validate_literature_suite.py`, `python3 scripts/validate_hummingbird.py`, and native Rust `lamx validate run hydro_m1`:

| Benchmark / Reference | Metric | Measured Error / Agreement | Status |
|---|---|---:|---|
| **Scribanti Wall-Sided Analytical Formula** (`M1`) | Exact $GZ(\phi)$ & $BM_T$ | **`2.4 × 10⁻¹⁶`** | **PASS** |
| **Smooth Wigley Analytical Hull** (`M1`) | Displaced volume $V$ / $BM_L$ | **`0.06%`** $V$, **`0.033%`** $BM_L$ | **PASS** |
| **Southampton NPL 10-Model Hull Series** (R71 EFD) | Block coeff. $C_B$ / slenderness $L/\nabla^{1/3}$ | **`0.045%`** $C_B$, **`0.30%`** slenderness | **PASS** |
| **Hummingbird NACRA F18 Catamaran** (vs. OpenFOAM) | Volume, LCB / $BM_L$ | **`0.00%`** vol & LCB, **`0.01%`** $BM_L$ | **PASS** |
| **DSYHS Sysser 01 / 16 / 19 / 20** (towing-tank CAD) | Upright volume / `30°` heeled volume closure | **`0.02%–0.93%`** vol, **`dV ≤ 1.9 × 10⁻¹⁶`** | **PASS** |
| **ITTC S-175** (vs. Capytaine) & **Fridsma Model A** | Displaced volume | **`0.04%`** (S-175), **`0.01%`** (Fridsma A) | **PASS** |

---

## 3. `@grad` Variational B-Spline Hull + Kato/Ikeda/Bilge-Keel Roll-Damping Co-Design (`hull_roll_opt.lay`, PR #194)

`lam_hydro/hull_roll_opt.lay` (`1` `@grad` entrypoint: `hull_vbs_roll_hydro_f64`, `2` test cases in `lam_hydro/problems_hull_roll_opt.json`) composes the thin-plate-fair variational bicubic B-spline solver (`Solver.luSolve`) directly with `stdlib/roll_damping.lam` (Kato skin friction, Ikeda 1977 sectional eddy shedding, forward-speed hull lift $B_L$, and bilge-keel normal/hull/lift terms $B_{\text{BKN0}}, B_{\text{BKH0}}, B_{\text{BKL}}$; wave-making $B_W$ strictly excluded under the Force-Ownership Ledger to avoid double-counting when coupled with `lam_hullwave`).

- **Exact Reverse-Mode `@grad` Verification (`scripts/gen_hull_roll_opt.py` & `scripts/test_roll_damping_and_closure.py`)**:
  - Live C99 `.vjp` matches central finite differences across B-spline curve-network targets `(x, y, z)` and bilge-keel dimensions `(bBk, lBk)` to **`3.35 × 10⁻¹⁰`**, passing full multi-backend parity (`VM`, `C99`, `c-emu`, `Metal`) and exact geometric scale invariance checks.
  - Coupled with `lam_hullwave` M8 on IIHR DTMB 5512 (`Fr = 0.069`), bilge-keel damping increment $\zeta_{\text{BK}} - \zeta_{\text{BH}} = 0.0431$ matches IIHR EFD `0.0429` (`+0.5%`), and ACE Southern Ocean equal-energy JONSWAP 6-DOF roll RMS drops `-8.8%` (bare hull) / `-15.0%` (bilge keels).
