+++
title = "Unified Hydrodynamic Architecture"
slug = "hydro-architecture"
category = "Methods & Formats"
summary = "How Laminate Physics unifies geometry, turbulence, VOF advection, multigrid, and visualization in shared stdlib layers while connecting specialized PDE cores via Stage-2 Hybrid VOF and zero-translation HullWave-to-VOF warm-start."
aliases = ["Architecture", "Stage-2 Hybrid", "stdlib"]
nav_order = 5

[infobox]
subtitle = "Shared stdlib & Multi-Fidelity Coupling"
[[infobox.rows]]
label = "Shared layers"
value = "`stdlib/{turbulence,vof,multigrid,lbm,...}.lam`"
[[infobox.rows]]
label = "PDE cores"
value = "[[HullWave]], [[InterFoam VOF]], [[6-DOF Seakeeping]]"
[[infobox.rows]]
label = "Moving-hull VOF"
value = "Stage-2 Hybrid (`sk0..sk6`, 20-float `SkSCell`)"
[[infobox.rows]]
label = "Warm-start bridge"
value = "Exact σ-grid chain rule (`~2.45×` spin-up)"
[[infobox.rows]]
label = "Unified viz"
value = "[[Visualization (render, serve, view)|lam-render & lamx serve]]"
+++

Rather than forcing inviscid potential flow and two-phase viscous Navier–Stokes into a single monolithic solver, Laminate Physics unifies everything curved hulls share into a common **`stdlib/`** layer and connects specialized PDE cores through one geometry format ([[SDFBrick]]) and a zero-translation multi-fidelity bridge.

## Shared `stdlib` single source of truth

Over 500 net lines of previously duplicated geometry, wave generation, rigid-body kinematics, turbulence, advection, and multigrid code are consolidated into `stdlib/` modules imported across `lam_hullwave`, `lam_interfoam`, `lam_seakeeping`, and `lam_les`:

| Shared Layer | Responsibility | Consumers |
|---|---|---|
| **Geometry (`SDFBrick` v2)** | Two-level sparse-fine + coarse SDF evaluation, normal & curvature probes | [[HullWave]], [[InterFoam VOF]], [[6-DOF Seakeeping]], [[Single-Phase LES]], `lam-render` |
| **Turbulence (`stdlib/turbulence.lam`)** | Menter (2003) `k–ω SST`, Larsen–Fuhrman wave limiter, Egorov free-surface damping, Spalding wall law, Vreman & WALE LES | [[InterFoam VOF]], [[6-DOF Seakeeping]], [[Single-Phase LES]] |
| **VOF & Advection (`stdlib/vof.lam`)** | Geometric 3D MYC-PLIC Strang sub-stepping, bounded QUICK/LUST + MC-TVD blending | `lam_vof`, [[InterFoam VOF]], [[6-DOF Seakeeping]] |
| **Linear Solvers (`stdlib/multigrid.lam`)** | Geometric multigrid and MG-PCG Poisson solvers on stretched rectilinear grids | [[HullWave]], [[InterFoam VOF]], [[6-DOF Seakeeping]] |
| **Visualization (`crates/lam-render`)** | Shared `VolumeFieldArtifact`, `WaveFieldArtifact`, and `SequenceManifest` rendering | All solvers → [[Visualization (render, serve, view)]] |

## Why Stage-2 Hybrid beat pure-binary moving GCIBM on curved hulls

On fixed bodies, [[InterFoam VOF]] pairs sharp fluid-side [[GCIBM]] with flow-parallel `if6` curvature wall-pressure reconstruction and a 6-component wrench. On *freely moving* 6-DOF curved hulls in waves, however, a head-to-head Apple Silicon Metal GPU A/B experiment showed that pure binary solid/fluid cell flipping introduces force jitter as the hull moves across cell centers.

[[6-DOF Seakeeping]] therefore uses the **Stage-2 Hybrid stretched VOF pipeline** (`sk0..sk6` on a 20-float `SkSCell` with zero ABI change), combining three targeted improvements with `0–3%` wall-time overhead and zero fault/clamp hits:

1. **Thin-sheet sealing (PR #225):** `sk0_sdf_stretched_two_level_hull` tests 5 sample points along each cell-to-cell segment whenever 1-Lipschitz pruning cannot rule out a thin hull shell, eliminating fluid leakage across thin stems or transom plates.
2. **Fluid-side GCIBM shear probe (PR #229):** `gcibmStretchedCutNormalArea` computes a medial-axis-protected outward fluid normal and projected wetted area, while `skhWallProbeView` samples the outer fluid velocity for smooth Spalding wall shear without binary cell-popping pressure spikes.
3. **Free-surface QUICK/LUST blending (PR #229):** `vofQuickTvdFaceVec3` blends bounded 3rd-order QUICK/LUST in single-phase water with monotone 2nd-order MC-TVD across the 833:1 air–water interface, preserving wave steepness over 60-second irregular realizations.

## Zero-translation HullWave → VOF warm-start

Because every canonical hull brick in `validation/bricks/` shares one body frame (forward `−x`, starboard `+y`, up `+z`), `lamx seakeeping multifidelity` (`crates/lam-seakeeping`) projects a converged [[HullWave]] steady solve straight into the stretched 3D VOF wave basin in memory:

- **Frame alignment & static LCB taring:** `lam_hullwave` advances a hull along `+x_hw` through still water, whereas `lam_seakeeping` sends a stream `(+U, 0, 0)` past a bow facing `−x_sk`. Composing the frame mapping and taring static LCB aligns equilibrium sinkage and trim with zero drift.
- **Exact σ-grid chain rule → VOF initial condition:** `MetalSteadySolver` exposes waterplane-filled η(*x*, *y*) and 3D potential φ(*x*, *y*, σ) directly from Metal shared memory. Evaluating the exact σ-coordinate chain rule yields divergence-free subsurface velocities `(u, v, w)` and VOF fill fraction α everywhere on the stretched `SkSCell` grid.
- **Measured speedup:** Across [[Wigley Hull|Journée Wigley IV]] (`Fn = 0.20`, 2-DOF), Southampton NPL 4b (`Fn = 0.45`, transom), and NPL 4b Catamaran (`s/L = 0.30`, dual-focus stretched), warm-starting cuts viscous tank spin-up by **~2.45×**.

## Verification gates

All architectural boundaries are enforced automatically on every PR:

```bash
bazel test //bazel:build_graph_sync_test //bazel:verification_coverage_test
bazel test -c opt --config=rust //crates/lam-seakeeping:... //crates/lam-cfd:...
```

## See also

- [[Stretched Grids & Tank Limits]] — rectilinear axis stretching & open-water confinement
- [[GCIBM]] — fixed-body sharp immersed boundary & `if6` curvature wall pressure
- [[CLI & Workflows (lamx)]] — Rust crate layout & `lamx seakeeping multifidelity`
