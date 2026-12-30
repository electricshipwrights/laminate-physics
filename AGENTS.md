# Laminate Physics — Contributor & Agent Guide

This repository contains Laminate v2 (`.lam` / `.lay`) marine hydrodynamics solvers compiled to Apple Metal, C99, and `.lamp` studio plugins, an 11-crate Rust runtime & unified `lamx` CLI (`crates/`), and ASME V&V 20 verification plus empirical towing-tank / wind-tunnel validation suites.

## Preferred vs. Superseded Solvers & Internal Techniques

New features, benchmarks, demos, and optimization workflows MUST build on the **Preferred** pipelines and kernels below. **Superseded** solvers live under `archive/` (excluded from Bazel via `.bazelignore` and from `//:studio_lamps`). **Superseded internal kernels** remain in active `.lay` files solely for golden parity oracles and legacy regression baselines—do not add new callers to them.

### Archived Solver Packages (`archive/`)

| Superseded Package | Why Superseded | Preferred Replacement |
|---|---|---|
| `archive/lam_urans` | Slower and lower accuracy than `lam_les` / `lam_interfoam`; uncalibrated coarse-grid drag | `lam_les` (single-phase 3D wakes/TGV) or `lam_interfoam` SDF + `if2_sdf_mom_sst_predict` (EFD-validated viscous hulls & foils) |
| `archive/lam_wave_ib` | Linearized Dawson free surface, `nx ≤ 512` cap, 20–38% upwind damping | `lam_hullwave` (3D nonlinear σ-grid, 6-DOF, WLS, dry-transom BC, VLM foils) + `lam_hullwave/hullwave_grad{,_2dof}.lay` (`@grad`) |
| `archive/lam_rankine` | Linearized Dawson panel BEM; requires surface-panel meshing; breaks down at `Fn ≥ 0.45` | `lam_hullwave` + `lam_hullwave/hullwave_grad{,_2dof}.lay` (operates directly on two-level SDF bricks) |
| `archive/lam_kochin` | Linearized thin-ship (Michell/Havelock) wave resistance at fixed attitude; breaks down 2–5× on non-slender hulls | `lam_hullwave` (3D nonlinear σ-grid, free 2-DOF sinkage+trim, wet-to-dry transom BC, catamaran tunnels) |
| `archive/lam_ad` | Thin-ship `@grad` mesh-vertex wave drag (`kochin_ad.lay`); same linearized fixed-attitude limits | `lam_hullwave/hullwave_grad{,_2dof,_foiling}.lay` + `lam_cad/hull_cad.lay` (`@grad` nonlinear 2-DOF hull & foiling co-design) |
| `archive/lam_froude` (and `archive/stdlib/panels.{lam,lay}`) | Quad panel/wake influence matrix assembly only (not a standalone flow solver; no active callers) | `lam_hullwave` (3D nonlinear σ-grid potential flow on SDF bricks) & `lam_hullwave/hullwave_vlm*` / `prop_vlm_grad` (lifting foils & propellers) |

### Superseded Internal Kernels (Active `.lay` Files)

| Technique / Kernel(s) | Status | Preferred Replacement |
|---|---|---|
| Heavy-Ball Jacobi Poisson: `if4_prgh_poisson`, `if4_sdf_prgh_poisson`, `sk4_prgh_poisson` | Parity oracle / legacy regression only (5×–80× slower) | Sync-free 5-level Exact-Galerkin MG (`if4_prgh_mg`, `if4_sdf_prgh_mg`, `sk4_prgh_mg`) or 8-level FV-scaled MG-PCG (`if4_prgh_poisson_pcg`, `if4_sdf_prgh_poisson_pcg`, `sk4_prgh_poisson_pcg`) |
| Split-step CICSAM–MULES: `if1a_cicsam_limiters`, `if1b_cicsam_advance`, `if1a_sdf_cicsam_limiters`, `if1b_sdf_cicsam_advance`, `sk1a_cicsam_limiters`, `sk1b_cicsam_advance` | Legacy split-step baselines (4.2×–5.6× more wave damping than PLIC) | Start-of-step consistent Geometric MYC-PLIC (`if1_plic_advect`, `if1_sdf_stretched_plic_advect` + `if2_sdf_stretched_mom_sst_visc`, `sk1_plic_advect`) or coupled `if5_vof_vel_step` / `if5_sdf_{stretched_,}vof_vel_step` / `if5_sdf_{stretched_,}plic_vof_vel_step` / `sk5_vof_vel_step`. *(Note: `if5_vel_correct`, `if5_sdf_stretched_vel_correct`, and `sk5_vel_correct` are actively used as the velocity-projection stage after `if1*_plic_advect` / `sk1_plic_advect`.)* |
| Algebraic MULES VOF testbed: `vof1_mules_limiters`, `vof2_mules_advance` | Legacy algebraic VOF benchmark | 3D Geometric MYC-PLIC + Weymouth–Yue Strang pair (`vof4_plic_xyz` + `vof4_plic_zyx`: `0.41%` L1, `p = 2.03`). Keep `vof3_evolve_two_level_f64` only when `@grad` differentiability through VOF advection is needed. |
| Block-mask `lam_interfoam` (`if1..if6`) on curved hulls/foils | Staircase geometry (14–20% buoyancy error on spheres) | Sharp fluid-side GCIBM SDF pipeline (`if0_sdf_{stretched_,}two_level_{geom,craft_geom}` + `if1..if6_sdf{,_stretched}`). Use block-mask `if1..if6` only for axis-aligned tanks/boxes (e.g. MARIN dam break). |
| Single-level dense SDF brick init: `sk0_sdf_brick_hull`, `sk0_sdf_brick_craft` | Legacy format-v1 dense brick | Format-v2 two-level sparse-fine + coarse (`sk0_sdf_two_level_hull`, `sk0_sdf_two_level_craft`) |
| Single-equation SA predictors (`if2_sdf_mom_sa_predict`, `sk2_mom_sa_predict`) on irregular seas or separating/high-AoA foils | Faster attached-flow baseline (~2.5×/step, zero aux buffer), but overdamps long irregular waves & collapses early in stall | Menter (2003) two-equation `k-ω SST` with Larsen–Fuhrman (2018) wave limiter & Egorov (2004) free-surface damping (`if2_sdf_mom_sst_predict`, `sk2_mom_sst_predict`) |

### Active Solver Selection Quick Map

- **Unified CLI, declarative workflows, headless rendering, remote live viewer & fast native validation:** `crates/lamx/` (`lamx`, 41 `workflow.toml` ops across 11 Rust crates, `lam-render` PNG/APNG/storyboard/`.vtr`, live remote HTML/SSE viewer via `lamx serve` & `--serve` over Tailscale/SSH, and 11 native Rust `lamx validate` suites)
- **CAD file import, variational B-spline hull CAD & propeller blade CAD:** `lam_cad` (`cad_import.lamp` native Swift STEP/IGES/3DM importer, `hull_cad.lay`, `prop_cad.lay`; `swift test --package-path lam_cad`)
- **Hydrostatics, GZ, roll-damping co-design:** `lam_hydro` (`hydrostatics.lay`, `hull_roll_opt.lay`)
- **Fast steady/unsteady wave drag, 6-DOF inviscid seakeeping, lifting hydrofoils:** `lam_hullwave` (forward GPU) and `lam_hullwave/hullwave_grad{,_2dof,_foiling,_td}.lay` / `hullwave_vlm_grad.lay` (`@grad`)
- **Fast 6-DOF frequency-domain RAO polars & `@grad` strip theory:** `lam_seakeeping/seakeeping_strip.lay`
- **Propeller VLM `@grad` optimization & self-propulsion / actuator disk:** `lam_hullwave/prop_vlm_grad.lay`, `lam_hullwave/self_propulsion.lay`
- **Single-phase 3D wakes & eddy decay:** `lam_les`
- **Two-phase viscous hulls, foils, slamming, cavitation:** `lam_interfoam` (SDF + sharp GCIBM + `k-ω SST` / LES + MG / MG-PCG + MYC-PLIC, uniform & rectilinear stretched)
- **Two-phase viscous 6-DOF seakeeping, Stage-2 hybrid stretched grids & HullWave→VOF warm-start:** `lam_seakeeping/seakeeping.lay` (forward GPU, incl. `sk2_stretched_mom_sst_hybrid_predict` & `sk6_stretched_forces_moments_hybrid` + dual-focus HullWave→VOF warm-start in `#229/#231/#252/#262` / `seakeeping.multifidelity`)

## Repo Conventions & Verification

- **Build graph sync:** Run `python3 bazel/check_build_sync.py` (or `bazel test //bazel:build_graph_sync_test`) after adding/moving/removing `.lam`, `.lay`, `BUILD.bazel`, or `scripts/test_*.py` files.
- **Verification coverage & SQE specs (PR #259):** Whenever you add, rename, or remove an active kernel or pipeline, update `validation/verification/specs.json` and run `python3 bazel/check_verification_coverage.py` (enforces active kernel coverage, `@grad` CI coverage, and strong-sense specs).
- **Automated V&V scorecard (PR #205):** Run `python3 scripts/scorecard.py check` to verify scorecard schema/staleness, and regenerate `validation/SCORECARD.md` via `python3 scripts/scorecard.py render` after recording new suite runs.
- **Rust CLI & crates (`crates/`):** Run `bazel test -c opt --config=rust //...` after Rust changes, and keep `crates/lamx/SKILL.md` and `docs/lamx.html` synchronized whenever `lamx` CLI commands, flags, or `workflow.toml` ops change.
- **Plugin guides:** Every bundle in `//:studio_lamps` ships its sibling `<pkg>/<name>.guide.md` inside the `.lamp` as `guide.md`; Lam Studio's `describe_solver` shows it to MCP agents, and it is the only documentation they get. Whenever you add, rename, or remove a kernel, or change a kernel's inputs, buffer layouts, units, or conventions, update the guide in the same change and run `python3 bazel/check_lamp_guides.py` (or `bazel test //bazel:lamp_guides_test`). After changing a worked example or the behaviour it checks, also execute it: `bazel build //:studio_lamps && python3 bazel/check_lamp_guides.py --run --lam-stage /path/to/lam-stage <bundle>`. Format reference: `lam_hydro/hydrostatics.guide.md`.
- **Metal shader snapshots:** Whenever any `.lam` or `.lay` file in a snapshotted corpus changes (including comments), regenerate with the CI-pinned `lam` compiler from `laminate.toml` (`python3 scripts/regen_metal_snapshots.py`) and verify `python3 scripts/regen_metal_snapshots.py --check`.
- **Docs parity:** Keep `docs/SOLVERS.md` and `docs/solvers.html` in exact 1-to-1 symbol parity, keep the hub cards in `docs/validation.html` synchronized with the 6 rung pages in `docs/validation/*.html`, and keep `docs/hydro-architecture.html` synchronized whenever shared `stdlib` layers or multi-fidelity HullWave→VOF / Stage-2 hybrid pipelines change.
- **Calibration vs. Blind Validation independence:** Following Oberkampf & Trucano (2002, §4.1.2, §4.3 Guideline 4), every empirical dataset in `validation/literature/` and every empirical suite in `scripts/scorecard_suites.py` is classified as `calibration_dev` or `blind_validation` in `validation/CALIBRATION_MANIFEST.json` / `.md` (audited by `python3 scripts/scorecard.py check`). **Never tune solver constants, closure switches, wall-function caps, GCIBM smoothing widths, transom thresholds, or grid placements against `blind_validation` benchmarks.** If a `blind_validation` case is ever used for parameter tuning, it MUST be permanently reclassified to `calibration_dev` in `validation/CALIBRATION_MANIFEST.json`, `validation/CALIBRATION_MANIFEST.md`, and `scripts/scorecard_suites.py` in the same PR.
